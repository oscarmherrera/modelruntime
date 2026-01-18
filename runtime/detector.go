package runtime

import (
	"os/exec"
	goruntime "runtime"
	"strings"
)

type Platform struct {
	OS            string
	Arch          string
	HasCUDA       bool
	HasROCm       bool
	HasMetal      bool
	VLLMAvail     bool
	LlamaCppAvail bool
}

func DetectPlatform() *Platform {
	p := &Platform{
		OS:   goruntime.GOOS,
		Arch: goruntime.GOARCH,
	}

	p.HasCUDA = detectCUDA()
	p.HasROCm = detectROCm()
	p.HasMetal = detectMetal()
	p.VLLMAvail = detectVLLM()
	p.LlamaCppAvail = detectLlamaCpp()

	return p
}

func detectCUDA() bool {
	cmd := exec.Command("nvidia-smi")
	return cmd.Run() == nil
}

func detectROCm() bool {
	cmd := exec.Command("rocminfo")
	output, err := cmd.Output()
	if err != nil {
		return false
	}
	return strings.Contains(string(output), "Agent")
}

func detectMetal() bool {
	if goruntime.GOOS != "darwin" {
		return false
	}
	cmd := exec.Command("uname", "-m")
	output, err := cmd.Output()
	if err != nil {
		return false
	}
	return strings.TrimSpace(string(output)) == "arm64"
}

func detectVLLM() bool {
	if _, err := exec.LookPath("vllm"); err == nil {
		return true
	}
	if _, err := exec.LookPath("python3"); err != nil {
		return false
	}
	cmd := exec.Command("python3", "-c", "import vllm")
	return cmd.Run() == nil
}

func detectLlamaCpp() bool {
	if _, err := exec.LookPath("llama-server"); err == nil {
		return true
	}
	_, err := exec.LookPath("llama.cpp")
	return err == nil
}

func (p *Platform) HasGPU() bool {
	return p.HasCUDA || p.HasROCm || p.HasMetal
}

func (p *Platform) PreferredBackend() Backend {
	if p.VLLMAvail && (p.HasCUDA || p.HasROCm) {
		return BackendVLLM
	}
	if p.LlamaCppAvail {
		return BackendLlamaCpp
	}
	return ""
}

func (p *Platform) Diagnose() []string {
	var diag []string

	diag = append(diag, "Platform: "+p.OS+"/"+p.Arch)

	if p.HasCUDA {
		diag = append(diag, "GPU: CUDA detected (nvidia-smi found)")
	} else if p.HasROCm {
		diag = append(diag, "GPU: ROCm detected")
	} else if p.HasMetal {
		diag = append(diag, "GPU: Apple Silicon Metal available")
	} else {
		diag = append(diag, "GPU: None detected (CPU mode)")
	}

	if p.VLLMAvail {
		diag = append(diag, "vLLM: Available")
	} else {
		diag = append(diag, "vLLM: Not found (install with 'pip install vllm')")
	}

	if p.LlamaCppAvail {
		diag = append(diag, "llama.cpp: Available (llama-server found)")
	} else {
		diag = append(diag, "llama.cpp: Not found (install llama-server)")
	}

	preferred := p.PreferredBackend()
	if preferred != "" {
		diag = append(diag, "Preferred backend: "+string(preferred))
	} else {
		diag = append(diag, "Preferred backend: NONE (no runtime available)")
	}

	return diag
}
