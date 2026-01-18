package merlin

import (
	"context"
	"time"

	"github.com/oscarmherrera/modelruntime/provider"
	"github.com/oscarmherrera/modelruntime/runtime"
)

type CompletionRequest struct {
	SystemPrompt string
	UserPrompt   string
	Messages     []Message
	MaxTokens    int
	Temperature  float64
}

type Message struct {
	Role    string
	Content string
}

type CompletionResponse struct {
	Text      string
	Raw       any
	TokensIn  int
	TokensOut int
	Latency   time.Duration
}

type LLMProvider interface {
	Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error)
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

func (a *Adapter) Complete(ctx context.Context, req CompletionRequest) (CompletionResponse, error) {
	start := time.Now()

	var messages []provider.Message

	if req.SystemPrompt != "" {
		messages = append(messages, provider.Message{
			Role:    "system",
			Content: req.SystemPrompt,
		})
	}

	for _, m := range req.Messages {
		messages = append(messages, provider.Message{
			Role:    m.Role,
			Content: m.Content,
		})
	}

	if req.UserPrompt != "" {
		messages = append(messages, provider.Message{
			Role:    "user",
			Content: req.UserPrompt,
		})
	}

	chatReq := provider.ChatRequest{
		Messages:    messages,
		MaxTokens:   req.MaxTokens,
		Temperature: req.Temperature,
	}

	resp, err := a.embedded.Chat(ctx, chatReq)
	if err != nil {
		return CompletionResponse{}, err
	}

	return CompletionResponse{
		Text:      resp.Content,
		TokensIn:  resp.Usage.PromptTokens,
		TokensOut: resp.Usage.CompletionTokens,
		Latency:   time.Since(start),
		Raw:       resp.Raw,
	}, nil
}

func (a *Adapter) Close() error {
	return a.embedded.Close()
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
