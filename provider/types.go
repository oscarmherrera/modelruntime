package provider

import (
	"context"
	"encoding/json"

	"github.com/oscarmherrera/modelruntime/runtime"
)

type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

type ToolCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ToolDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters"`
}

type ChatRequest struct {
	Model       string
	Messages    []Message
	Temperature float64
	MaxTokens   int
	Stop        []string
	Tools       []ToolDef
}

type ChatResponse struct {
	Content      string
	ToolCalls    []ToolCall
	FinishReason string
	Usage        Usage
	Raw          []byte
}

type Usage struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
}

type Provider interface {
	EnsureReady(ctx context.Context) error
	Chat(ctx context.Context, req ChatRequest) (*ChatResponse, error)
	ChatWithTools(ctx context.Context, req ChatRequest, tools []ToolDef) (*ChatResponse, error)
	Close() error
	Endpoint(ctx context.Context) (*runtime.Endpoint, error)
	State() runtime.RunnerState
	Backend() runtime.Backend
}
