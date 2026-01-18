package excalibur

import (
	"context"
	"encoding/json"

	"github.com/oscarmherrera/modelruntime/provider"
	"github.com/oscarmherrera/modelruntime/runtime"
)

type Request struct {
	Role     string
	System   string
	Messages []Message
}

type Message struct {
	Role       string
	Content    string
	ToolCalls  []ToolCall
	ToolCallID string
}

type ToolCall struct {
	ID        string
	Name      string
	Arguments string
}

type ToolDef struct {
	Name        string
	Description string
	Parameters  json.RawMessage
}

type Response struct {
	Content      string
	ToolCalls    []ToolCall
	Usage        Usage
	FinishReason string
}

type Usage struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
}

type ModelProvider interface {
	Complete(ctx context.Context, req *Request) (*Response, error)
	CompleteWithTools(ctx context.Context, req *Request, tools []ToolDef) (*Response, error)
}

type Adapter struct {
	embedded *provider.EmbeddedProvider
}

func NewAdapter(cfg runtime.Config) (*Adapter, error) {
	p, err := provider.NewEmbeddedProvider(cfg)
	if err != nil {
		return nil, err
	}
	return &Adapter{embedded: p}, nil
}

func (a *Adapter) Complete(ctx context.Context, req *Request) (*Response, error) {
	return a.CompleteWithTools(ctx, req, nil)
}

func (a *Adapter) CompleteWithTools(ctx context.Context, req *Request, tools []ToolDef) (*Response, error) {
	var messages []provider.Message

	if req.System != "" {
		messages = append(messages, provider.Message{
			Role:    "system",
			Content: req.System,
		})
	}

	for _, m := range req.Messages {
		msg := provider.Message{
			Role:       m.Role,
			Content:    m.Content,
			ToolCallID: m.ToolCallID,
		}

		if len(m.ToolCalls) > 0 {
			msg.ToolCalls = make([]provider.ToolCall, len(m.ToolCalls))
			for i, tc := range m.ToolCalls {
				msg.ToolCalls[i] = provider.ToolCall{
					ID:        tc.ID,
					Name:      tc.Name,
					Arguments: tc.Arguments,
				}
			}
		}

		messages = append(messages, msg)
	}

	var providerTools []provider.ToolDef
	for _, t := range tools {
		providerTools = append(providerTools, provider.ToolDef{
			Name:        t.Name,
			Description: t.Description,
			Parameters:  t.Parameters,
		})
	}

	chatReq := provider.ChatRequest{
		Messages: messages,
		Tools:    providerTools,
	}

	resp, err := a.embedded.ChatWithTools(ctx, chatReq, nil)
	if err != nil {
		return nil, err
	}

	result := &Response{
		Content:      resp.Content,
		FinishReason: resp.FinishReason,
		Usage: Usage{
			PromptTokens:     resp.Usage.PromptTokens,
			CompletionTokens: resp.Usage.CompletionTokens,
			TotalTokens:      resp.Usage.TotalTokens,
		},
	}

	if len(resp.ToolCalls) > 0 {
		result.ToolCalls = make([]ToolCall, len(resp.ToolCalls))
		for i, tc := range resp.ToolCalls {
			result.ToolCalls[i] = ToolCall{
				ID:        tc.ID,
				Name:      tc.Name,
				Arguments: tc.Arguments,
			}
		}
	}

	return result, nil
}

func (a *Adapter) Close() error {
	return a.embedded.Close()
}

func (a *Adapter) EnsureReady(ctx context.Context) error {
	return a.embedded.EnsureReady(ctx)
}

func (a *Adapter) State() runtime.RunnerState {
	return a.embedded.State()
}

func (a *Adapter) Backend() runtime.Backend {
	return a.embedded.Backend()
}

func (a *Adapter) Diagnose() []string {
	return a.embedded.Diagnose()
}
