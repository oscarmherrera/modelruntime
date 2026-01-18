package provider

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"

	"github.com/oscarmherrera/modelruntime/openai"
	"github.com/oscarmherrera/modelruntime/runtime"
)

type EmbeddedProvider struct {
	supervisor *runtime.Supervisor
	client     *openai.Client
	config     runtime.Config
	mu         sync.RWMutex
}

func NewEmbeddedProvider(cfg runtime.Config) (*EmbeddedProvider, error) {
	supervisor := runtime.NewSupervisor(cfg)

	return &EmbeddedProvider{
		supervisor: supervisor,
		client:     openai.NewClient(openai.ClientConfig{}),
		config:     cfg,
	}, nil
}

func (p *EmbeddedProvider) EnsureReady(ctx context.Context) error {
	endpoint, err := p.supervisor.EnsureRunning(ctx)
	if err != nil {
		return err
	}

	p.mu.Lock()
	p.client.SetBaseURL(endpoint.BaseURL)
	p.client.SetAPIKey(endpoint.APIKey)
	p.mu.Unlock()

	return nil
}

func (p *EmbeddedProvider) Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error) {
	return p.ChatWithTools(ctx, req, nil)
}

func (p *EmbeddedProvider) ChatWithTools(ctx context.Context, req ChatRequest, tools []ToolDef) (*ChatResponse, error) {
	if err := p.EnsureReady(ctx); err != nil {
		return nil, fmt.Errorf("ensuring embedded server ready: %w", err)
	}

	p.supervisor.RecordUsage()

	endpoint, err := p.supervisor.EnsureRunning(ctx)
	if err != nil {
		return nil, err
	}

	messages := make([]openai.Message, len(req.Messages))
	for i, m := range req.Messages {
		messages[i] = openai.Message{
			Role:       m.Role,
			Content:    m.Content,
			ToolCallID: m.ToolCallID,
		}

		if len(m.ToolCalls) > 0 {
			messages[i].ToolCalls = make([]openai.ToolCall, len(m.ToolCalls))
			for j, tc := range m.ToolCalls {
				messages[i].ToolCalls[j] = openai.ToolCall{
					ID:   tc.ID,
					Type: "function",
					Function: openai.ToolCallFunction{
						Name:      tc.Name,
						Arguments: tc.Arguments,
					},
				}
			}
		}
	}

	if len(req.Tools) > 0 {
		tools = append(tools, req.Tools...)
	}

	var oaiTools []openai.ToolDef
	for _, t := range tools {
		oaiTools = append(oaiTools, openai.ToolDef{
			Type: "function",
			Function: openai.ToolFunctionDef{
				Name:        t.Name,
				Description: t.Description,
				Parameters:  t.Parameters,
			},
		})
	}

	model := req.Model
	if model == "" {
		model = endpoint.Model
	}

	oaiReq := openai.ChatRequest{
		Model:       model,
		Messages:    messages,
		Temperature: req.Temperature,
		MaxTokens:   req.MaxTokens,
		Stop:        req.Stop,
		Tools:       oaiTools,
	}

	resp, err := p.client.CreateChatCompletion(ctx, oaiReq)
	if err != nil {
		return nil, err
	}

	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("no choices in response")
	}

	choice := resp.Choices[0]

	rawBytes, _ := json.Marshal(resp)

	result := &ChatResponse{
		Content:      choice.Message.Content,
		FinishReason: choice.FinishReason,
		Usage: Usage{
			PromptTokens:     resp.Usage.PromptTokens,
			CompletionTokens: resp.Usage.CompletionTokens,
			TotalTokens:      resp.Usage.TotalTokens,
		},
		Raw: rawBytes,
	}

	if len(choice.Message.ToolCalls) > 0 {
		result.ToolCalls = make([]ToolCall, len(choice.Message.ToolCalls))
		for i, tc := range choice.Message.ToolCalls {
			result.ToolCalls[i] = ToolCall{
				ID:        tc.ID,
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments,
			}
		}
	}

	return result, nil
}

func (p *EmbeddedProvider) Close() error {
	return p.supervisor.Stop(context.Background())
}

func (p *EmbeddedProvider) Endpoint(ctx context.Context) (*runtime.Endpoint, error) {
	return p.supervisor.EnsureRunning(ctx)
}

func (p *EmbeddedProvider) State() runtime.RunnerState {
	return p.supervisor.State()
}

func (p *EmbeddedProvider) Backend() runtime.Backend {
	return p.supervisor.Backend()
}

func (p *EmbeddedProvider) Diagnose() []string {
	platform := runtime.DetectPlatform()
	diag := platform.Diagnose()
	diag = append(diag, fmt.Sprintf("Selected backend: %s", p.supervisor.Backend()))
	diag = append(diag, fmt.Sprintf("State: %s", p.supervisor.State()))
	return diag
}
