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

package common

import (
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"
)

// StepTime is how long an engine step with the given number of tokens takes.
type StepTime struct {
	Tokens int
	Time   time.Duration
}

// StepTimes holds the measured points of the time an engine step takes, in
// ascending order of tokens. Its text form is "1=16ms,2048=190ms".
type StepTimes []StepTime

// At returns the time of a step with the given number of tokens. It interpolates
// between points, and past the last one extends the line through the last two.
func (t StepTimes) At(tokens int) time.Duration {
	i := sort.Search(len(t), func(i int) bool { return t[i].Tokens >= tokens })
	if i == 0 {
		return t[0].Time
	}
	i = min(i, len(t)-1)
	from, to := t[i-1], t[i]
	share := float64(tokens-from.Tokens) / float64(to.Tokens-from.Tokens)
	return from.Time + time.Duration(share*float64(to.Time-from.Time))
}

// MarshalText implements encoding.TextMarshaler.
func (t StepTimes) MarshalText() ([]byte, error) {
	points := make([]string, len(t))
	for i, point := range t {
		points[i] = fmt.Sprintf("%d=%s", point.Tokens, point.Time)
	}
	return []byte(strings.Join(points, ",")), nil
}

// UnmarshalText implements encoding.TextUnmarshaler.
func (t *StepTimes) UnmarshalText(text []byte) error {
	*t = nil
	if len(text) == 0 {
		return nil
	}
	for _, point := range strings.Split(string(text), ",") {
		tokens, duration, _ := strings.Cut(strings.TrimSpace(point), "=")
		n, err := strconv.Atoi(tokens)
		if err != nil {
			return fmt.Errorf("%q is not <tokens>=<duration>: %w", point, err)
		}
		d, err := time.ParseDuration(duration)
		if err != nil {
			return fmt.Errorf("%q is not <tokens>=<duration>: %w", point, err)
		}
		if n < 1 || d <= 0 {
			return fmt.Errorf("%q must have at least one token and a positive duration", point)
		}
		if last := len(*t) - 1; last >= 0 && (n <= (*t)[last].Tokens || d < (*t)[last].Time) {
			return fmt.Errorf("%q must have more tokens than the point before it and not take less time", point)
		}
		*t = append(*t, StepTime{Tokens: n, Time: d})
	}
	if len(*t) < 2 {
		return errors.New("at least two points are needed")
	}
	return nil
}
