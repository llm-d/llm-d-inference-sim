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

package endpoint

import (
	"encoding/json"
	"fmt"
	"math"
	"testing"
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
