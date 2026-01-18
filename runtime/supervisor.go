package runtime

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/exec"
	"sync"
	"time"
)

type Supervisor struct {
	config   Config
	platform *Platform
	state    RunnerState
	endpoint *Endpoint
	cmd      *exec.Cmd
	backend  Backend
	mu       sync.RWMutex

	lastUsed time.Time
	stopCh   chan struct{}
}

func NewSupervisor(cfg Config) *Supervisor {
	return &Supervisor{
		config: cfg,
		state:  StateStopped,
		stopCh: make(chan struct{}),
	}
}

func (s *Supervisor) EnsureRunning(ctx context.Context) (*Endpoint, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.lastUsed = time.Now()

	if s.state == StateHealthy && s.endpoint != nil {
		return s.endpoint, nil
	}

	if s.state == StateStarting {
		s.mu.Unlock()
		err := s.waitForHealthy(ctx, 60*time.Second)
		s.mu.Lock()
		if err != nil {
			return nil, err
		}
		return s.endpoint, nil
	}

	if err := s.start(ctx); err != nil {
		return nil, err
	}

	return s.endpoint, nil
}

func (s *Supervisor) Health(ctx context.Context) error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if s.state != StateHealthy {
		return fmt.Errorf("runner not healthy: %s", s.state)
	}

	return s.checkHealth(ctx)
}

func (s *Supervisor) checkHealth(ctx context.Context) error {
	if s.endpoint == nil {
		return fmt.Errorf("no endpoint configured")
	}

	healthURL := s.endpoint.BaseURL + "/models"

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, healthURL, nil)
	if err != nil {
		return fmt.Errorf("create request: %w", err)
	}

	if s.endpoint.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+s.endpoint.APIKey)
	}

	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("health check request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("health check failed with status: %d", resp.StatusCode)
	}

	return nil
}

func (s *Supervisor) isHealthy(ctx context.Context) bool {
	return s.checkHealth(ctx) == nil
}

func (s *Supervisor) waitForHealthy(ctx context.Context, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)

	ticker := time.NewTicker(500 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			if time.Now().After(deadline) {
				return fmt.Errorf("health check timeout after %v", timeout)
			}

			if err := s.checkHealth(ctx); err == nil {
				return nil
			}
		}
	}
}

func (s *Supervisor) start(ctx context.Context) error {
	s.state = StateStarting

	port := s.config.BindPort
	if port == 0 {
		p, err := findFreePort()
		if err != nil {
			s.state = StateStopped
			return fmt.Errorf("finding free port: %w", err)
		}
		port = p
	}

	host := s.config.BindHost
	if host == "" {
		host = "127.0.0.1"
	}

	apiKey := s.config.APIKey
	if apiKey == "" {
		apiKey = "local-key"
	}

	backend, err := s.selectBackend()
	if err != nil {
		s.state = StateStopped
		return err
	}
	s.backend = backend

	switch backend {
	case BackendVLLM:
		err = s.startVLLM(ctx, host, port, apiKey)
	case BackendLlamaCpp:
		err = s.startLlamaCpp(ctx, host, port, apiKey)
	default:
		s.state = StateStopped
		return fmt.Errorf("unsupported backend: %s", backend)
	}

	if err != nil {
		s.state = StateStopped
		return err
	}

	if err := s.waitForReady(ctx); err != nil {
		s.state = StateStopped
		if s.cmd != nil && s.cmd.Process != nil {
			_ = s.cmd.Process.Kill()
		}
		return fmt.Errorf("server failed to become ready: %w", err)
	}

	s.state = StateHealthy
	go s.startMonitor()

	return nil
}

func (s *Supervisor) selectBackend() (Backend, error) {
	if s.platform == nil {
		s.platform = DetectPlatform()
	}

	prefer := s.config.Prefer
	if prefer == "" || prefer == BackendAuto {
		return s.platform.PreferredBackend(), nil
	}

	switch prefer {
	case BackendVLLM:
		if !s.platform.VLLMAvail {
			return "", fmt.Errorf("vLLM requested but not available")
		}
		if !s.platform.HasCUDA && !s.platform.HasROCm {
			return "", fmt.Errorf("vLLM requires CUDA or ROCm GPU")
		}
		return BackendVLLM, nil
	case BackendLlamaCpp:
		if !s.platform.LlamaCppAvail {
			return "", fmt.Errorf("llama.cpp requested but not available")
		}
		return BackendLlamaCpp, nil
	default:
		return "", fmt.Errorf("unknown backend preference: %s", prefer)
	}
}

func (s *Supervisor) startVLLM(ctx context.Context, host string, port int, apiKey string) error {
	modelID := s.config.VLLM.ModelID
	if modelID == "" {
		modelID = s.config.Model
	}
	if modelID == "" {
		modelID = "deepseek-ai/deepseek-coder-6.7b-instruct"
	}

	runMode := s.config.VLLM.RunMode
	if runMode == "" || runMode == "auto" {
		if _, err := exec.LookPath("vllm"); err == nil {
			runMode = "native"
		} else {
			runMode = "container"
		}
	}

	var cmd *exec.Cmd

	if runMode == "container" {
		containerRuntime := s.config.VLLM.Container.Runtime
		if containerRuntime == "" {
			if _, err := exec.LookPath("docker"); err == nil {
				containerRuntime = "docker"
			} else if _, err := exec.LookPath("podman"); err == nil {
				containerRuntime = "podman"
			} else {
				return fmt.Errorf("no container runtime found (docker or podman)")
			}
		}

		image := s.config.VLLM.Container.Image
		if image == "" {
			image = "vllm/vllm-openai:latest"
		}

		gpuDevices := s.config.VLLM.Container.GPUDevices
		if gpuDevices == "" {
			gpuDevices = "all"
		}

		args := []string{
			"run", "--rm",
			"--gpus", gpuDevices,
			"-p", fmt.Sprintf("%d:%d", port, port),
			"-e", "VLLM_API_KEY=" + apiKey,
			image,
			"--model", modelID,
			"--host", "0.0.0.0",
			"--port", fmt.Sprintf("%d", port),
		}

		cmd = exec.Command(containerRuntime, args...)
	} else {
		args := []string{
			"serve", modelID,
			"--host", host,
			"--port", fmt.Sprintf("%d", port),
			"--api-key", apiKey,
		}

		if s.config.VLLM.TensorParallelSize > 0 {
			args = append(args, "--tensor-parallel-size", fmt.Sprintf("%d", s.config.VLLM.TensorParallelSize))
		}
		if s.config.VLLM.GPUMemoryFraction > 0 {
			args = append(args, "--gpu-memory-utilization", fmt.Sprintf("%.2f", s.config.VLLM.GPUMemoryFraction))
		}
		if s.config.VLLM.MaxModelLen > 0 {
			args = append(args, "--max-model-len", fmt.Sprintf("%d", s.config.VLLM.MaxModelLen))
		}
		if s.config.VLLM.Quantization != "" {
			args = append(args, "--quantization", s.config.VLLM.Quantization)
		}

		cmd = exec.Command("vllm", args...)
	}

	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start vLLM: %w", err)
	}

	s.cmd = cmd
	s.endpoint = &Endpoint{
		BaseURL: fmt.Sprintf("http://%s:%d/v1", host, port),
		APIKey:  apiKey,
		Model:   modelID,
	}

	return nil
}

func (s *Supervisor) startLlamaCpp(ctx context.Context, host string, port int, apiKey string) error {
	modelPath := s.config.LlamaCpp.GGUFPath
	if modelPath == "" {
		modelPath = s.config.Model
	}
	if modelPath == "" {
		return fmt.Errorf("no GGUF model path specified")
	}

	binary := "llama-server"
	if _, err := exec.LookPath(binary); err != nil {
		binary = "llama.cpp"
		if _, err := exec.LookPath(binary); err != nil {
			return fmt.Errorf("llama-server or llama.cpp not found in PATH")
		}
	}

	args := []string{
		"--model", modelPath,
		"--host", host,
		"--port", fmt.Sprintf("%d", port),
		"--api-key", apiKey,
	}

	if s.config.LlamaCpp.ContextSize > 0 {
		args = append(args, "--ctx-size", fmt.Sprintf("%d", s.config.LlamaCpp.ContextSize))
	}
	if s.config.LlamaCpp.GPULayers != 0 {
		args = append(args, "--n-gpu-layers", fmt.Sprintf("%d", s.config.LlamaCpp.GPULayers))
	}
	if s.config.LlamaCpp.Threads > 0 {
		args = append(args, "--threads", fmt.Sprintf("%d", s.config.LlamaCpp.Threads))
	}

	for _, arg := range s.config.LlamaCpp.ExtraArgs {
		args = append(args, arg)
	}

	cmd := exec.Command(binary, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start llama.cpp: %w", err)
	}

	s.cmd = cmd
	s.endpoint = &Endpoint{
		BaseURL: fmt.Sprintf("http://%s:%d/v1", host, port),
		APIKey:  apiKey,
		Model:   modelPath,
	}

	return nil
}

func (s *Supervisor) waitForReady(ctx context.Context) error {
	deadline := time.Now().Add(5 * time.Minute)
	ticker := time.NewTicker(500 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			if s.isHealthy(ctx) {
				return nil
			}
			if time.Now().After(deadline) {
				return fmt.Errorf("timeout waiting for server to be ready")
			}
		}
	}
}

func (s *Supervisor) startMonitor() {
	idleTimeout := s.config.IdleShutdown
	if idleTimeout <= 0 {
		idleTimeout = 30 * time.Minute
	}

	healthTicker := time.NewTicker(30 * time.Second)
	idleTicker := time.NewTicker(1 * time.Minute)
	defer healthTicker.Stop()
	defer idleTicker.Stop()

	for {
		select {
		case <-s.stopCh:
			return
		case <-healthTicker.C:
			s.mu.Lock()
			if s.state == StateHealthy {
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				if err := s.checkHealth(ctx); err != nil {
					s.state = StateUnhealthy
				}
				cancel()
			}
			s.mu.Unlock()
		case <-idleTicker.C:
			s.mu.Lock()
			if s.state == StateHealthy && time.Since(s.lastUsed) > idleTimeout {
				s.mu.Unlock()
				ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
				_ = s.Stop(ctx)
				cancel()
				return
			}
			s.mu.Unlock()
		}
	}
}

func (s *Supervisor) RecordUsage() {
	s.mu.Lock()
	s.lastUsed = time.Now()
	s.mu.Unlock()
}

func (s *Supervisor) State() RunnerState {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.state
}

func (s *Supervisor) Backend() Backend {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.backend
}

func (s *Supervisor) GetEndpoint() *Endpoint {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if s.endpoint == nil {
		return nil
	}
	ep := *s.endpoint
	return &ep
}

func (s *Supervisor) Stop(ctx context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.state == StateStopped {
		return nil
	}

	s.state = StateStopping

	select {
	case <-s.stopCh:
	default:
		close(s.stopCh)
	}

	if s.cmd != nil && s.cmd.Process != nil {
		if err := s.cmd.Process.Signal(os.Interrupt); err != nil {
			_ = s.cmd.Process.Kill()
		}

		done := make(chan error, 1)
		go func() {
			_, err := s.cmd.Process.Wait()
			done <- err
		}()

		select {
		case <-done:
		case <-time.After(10 * time.Second):
			_ = s.cmd.Process.Kill()
		case <-ctx.Done():
			_ = s.cmd.Process.Kill()
			s.state = StateStopped
			s.cmd = nil
			s.endpoint = nil
			s.stopCh = make(chan struct{})
			return ctx.Err()
		}
	}

	s.state = StateStopped
	s.cmd = nil
	s.endpoint = nil
	s.stopCh = make(chan struct{})

	return nil
}

func findFreePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}
