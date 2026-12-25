/*
Copyright 2026 The llm-d-inference-sim Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package sglang

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

func TestSGLangDecisionsQuestionLimits(t *testing.T) {
	for _, tc := range []struct {
		name  string
		field string
		kind  string
		count int
		valid bool
	}{
		{"minimum options", "options", "choice", 2, true},
		{"maximum options", "options", "choice", 26, true},
		{"too many options", "options", "choice", 27, false},
		{"minimum levels", "levels", "score", 2, true},
		{"maximum levels", "levels", "score", 10, true},
		{"too many levels", "levels", "score", 11, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			values := make([]any, tc.count)
			for i := range values {
				label := fmt.Sprintf("label-%d", i)
				if tc.kind == "choice" {
					values[i] = map[string]string{"name": label}
				} else {
					values[i] = label
				}
			}
			raw, err := json.Marshal(map[string]any{
				"id": "q", "type": tc.kind, "question": "Which?", tc.field: values,
			})
			if err != nil {
				t.Fatal(err)
			}
			_, err = parseSGLangDecisionsQuestion(raw)
			if (err == nil) != tc.valid {
				t.Fatalf("valid = %t, got %v", tc.valid, err)
			}
		})
	}
}

func TestSGLangDecisionTemperatureLimits(t *testing.T) {
	for _, tc := range []struct {
		name        string
		temperature float64
		wantFirst   float64
	}{
		{"very low", math.SmallestNonzeroFloat64, 1},
		{"default", 1, 2.0 / 3},
		{"very high", math.MaxFloat64, 0.5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := sglangDecisionProbabilities(2, tc.temperature)
			if math.IsNaN(p[0]) || math.IsNaN(p[1]) || math.Abs(p[0]-tc.wantFirst) > 1e-12 || math.Abs(p[0]+p[1]-1) > 1e-12 {
				t.Fatalf("invalid probabilities at temperature %g: %v", tc.temperature, p)
			}
		})
	}
}

func TestSGLangDecisionsReadKwargs(t *testing.T) {
	for _, tc := range []struct {
		name  string
		field string
		valid bool
	}{
		{"absent", "", true},
		{"null", `"read_kwargs":null,`, true},
		{"empty object", `"read_kwargs":{},`, true},
		{"nonempty object", `"read_kwargs":{"foo":1},`, false},
		{"array", `"read_kwargs":[],`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"input":"x",` + tc.field + `"questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`
			req := endpoint.DecisionRequest{Protocol: newDecisionsProtocol(), DefaultModel: "m"}
			err := req.Unmarshal([]byte(body))
			if (err == nil) != tc.valid {
				t.Fatalf("valid = %t, got %v", tc.valid, err)
			}
			if !tc.valid && err.Error() != "This model does not support read_kwargs" {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestSGLangDecisionsAnswersPreserveOrder(t *testing.T) {
	req := endpoint.DecisionRequest{Protocol: newDecisionsProtocol(), DefaultModel: "m"}
	body := `{"input":"x","questions":[
		{"id":"z-last-alphabetically","type":"yes_no","question":"z?"},
		{"id":"q\"quoted","type":"yes_no","question":"quote?"},
		{"id":"a-first-alphabetically","type":"yes_no","question":"a?"}
	]}`
	if err := req.Unmarshal([]byte(body)); err != nil {
		t.Fatal(err)
	}
	protocol := req.Protocol.(*decisionsProtocol)
	raw, err := json.Marshal(protocol.BuildResponse(&req, "m", api.OpenAIDecisionUsage{}))
	if err != nil {
		t.Fatal(err)
	}
	var response struct {
		Answers json.RawMessage `json:"answers"`
	}
	if err := json.Unmarshal(raw, &response); err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(strings.NewReader(string(response.Answers)))
	if token, err := dec.Token(); err != nil || token != json.Delim('{') {
		t.Fatalf("expected JSON object, got %v (%v)", token, err)
	}
	for _, want := range []string{"z-last-alphabetically", "q\"quoted", "a-first-alphabetically"} {
		key, err := dec.Token()
		if err != nil || key != want {
			t.Fatalf("expected key %q, got %v (%v); answers: %s", want, key, err, response.Answers)
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			t.Fatal(err)
		}
	}
	if dec.More() {
		t.Fatal("unexpected trailing answer")
	}
}
