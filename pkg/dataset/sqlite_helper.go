/*
Copyright 2025 The llm-d-inference-sim Authors.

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

package dataset

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/ncruces/go-sqlite3/vfs/memdb"
)

// use constants for expected column names and types
const (
	idCol             = "id"
	promptHashCol     = "prompt_hash"
	genTokensCol      = "gen_tokens"
	nGenTokensCol     = "n_gen_tokens"
	idColType         = "INTEGER"
	promptHashColType = "BLOB"
	genTokensColType  = "JSON"
	nGenTokensColType = "INTEGER"
)

// memDBSeq makes the name of each in-memory database unique within the process
var memDBSeq atomic.Uint64

type sqliteHelper struct {
	logger    logr.Logger
	db        *sql.DB
	tableName string
	// memDBName is the memdb database holding the in-memory copy, empty for a file-based database
	memDBName string
	// validateContent makes verifyDB parse the gen_tokens of every record
	validateContent bool
	// hasRowid is the result of rowidSelectsRecord for the connected database
	hasRowid bool
	// byLengthMu guards byLength, which is nil until getLengthIndex builds it
	byLengthMu sync.Mutex
	byLength   []indexedRecord
}

// indexedRecord is a record of the length index, which takes about 16 bytes per record
type indexedRecord struct {
	// length is n_gen_tokens, which can be a fraction, or infinity if n_gen_tokens is not a number.
	// It is exact up to 2^53, far above any context window, and thus above any requested length.
	length float64
	rowid  int64
}

func newSqliteHelper(tableName string, validateContent bool, logger logr.Logger) *sqliteHelper {
	return &sqliteHelper{
		tableName:       tableName,
		validateContent: validateContent,
		logger:          logger,
	}
}

func (s *sqliteHelper) connectToDB(path string, useInMemory bool) error {
	s.closeDB()
	// check if file exists
	_, err := os.Stat(path)
	if err != nil {
		return fmt.Errorf("database file does not exist: %w", err)
	}

	if useInMemory {
		err = s.loadDatabaseInMemory(path)
		if err != nil {
			return err
		}
	} else {
		// Use file-based database (original behavior)
		s.db, err = sql.Open("sqlite3", "file:"+path+"?mode=ro")
		if err != nil {
			return fmt.Errorf("failed to open database: %w", err)
		}

		// Check if there are other connections to the database
		_, err = s.db.Exec("BEGIN EXCLUSIVE;")
		if err != nil {
			if closeErr := s.db.Close(); closeErr != nil {
				s.logger.Error(closeErr, "failed to close database after failing to acquire exclusive lock")
			}
			s.db = nil
			return fmt.Errorf("database is locked or has other active connections: %w", err)
		}
	}

	err = s.verifyDB()
	if err != nil {
		s.closeDB()
		return fmt.Errorf("failed to verify database: %w", err)
	}
	s.hasRowid = s.rowidSelectsRecord()

	if useInMemory {
		if err := s.ensurePromptHashIndex(); err != nil {
			s.logger.Error(err, "in-memory prompt lookups will scan the whole table")
		}
	} else if indexed, err := s.promptLookupUsesIndex(); err != nil {
		s.logger.Error(err, "failed to check the prompt hash index")
	} else if !indexed {
		s.logger.V(logging.WARN).Info("Dataset has no prompt hash index, prompt lookups will scan the whole table", "path", path)
	}

	count, err := s.getRecordsCount()
	if err != nil {
		s.logger.Error(err, "failed to get records count")
		s.closeDB()
		return fmt.Errorf("failed to query database: %w", err)
	}

	if useInMemory {
		s.logger.V(logging.INFO).Info("In-memory database connected successfully", "path", path, "records count", count)
	} else {
		s.logger.V(logging.INFO).Info("Database connected successfully", "path", path, "records count", count)
	}
	return nil
}

func (s *sqliteHelper) loadDatabaseInMemory(path string) error {
	s.logger.V(logging.INFO).Info("Loading database into memory...")
	start := time.Now()

	absPath, err := filepath.Abs(path)
	if err != nil {
		return fmt.Errorf("failed to resolve database path: %w", err)
	}

	// Every pooled connection that opens ":memory:" gets its own empty database,
	// while a memdb database named "/<name>" is shared by all of them. memdb also
	// keeps the data outside SQLite's per-connection memory limit (256 MB).
	// memdb.Create holds a reference, so the data survives the pool closing idle connections.
	s.memDBName = fmt.Sprintf("llmd-dataset-%d", memDBSeq.Add(1))
	memdb.Create(s.memDBName, nil)
	s.db, err = sql.Open("sqlite3", "file:/"+s.memDBName+"?vfs=memdb")
	if err != nil {
		s.closeDB()
		return fmt.Errorf("failed to create in-memory database: %w", err)
	}

	if err := s.copyIntoMemory(absPath); err != nil {
		s.closeDB()
		return err
	}

	loadTime := time.Since(start)
	s.logger.V(logging.INFO).Info("Database loaded into memory", "load_time", loadTime.String())
	return nil
}

// copyIntoMemory copies the dataset table from the file at path into the in-memory database.
// ATTACH applies only to the connection that runs it, so the copy runs on a single connection.
func (s *sqliteHelper) copyIntoMemory(path string) error {
	ctx := context.Background()
	conn, err := s.db.Conn(ctx)
	if err != nil {
		return fmt.Errorf("failed to get in-memory database connection: %w", err)
	}
	defer func() {
		if cerr := conn.Close(); cerr != nil {
			s.logger.Error(cerr, "failed to release in-memory database connection")
		}
	}()

	// vfs=os reads the file from disk; without it the name resolves through memdb to a new, empty database
	source := "file:" + (&url.URL{Path: path}).EscapedPath() + "?vfs=os&mode=ro"
	if _, err := conn.ExecContext(ctx, "ATTACH DATABASE ? AS source", source); err != nil {
		return fmt.Errorf("failed to attach source database: %w", err)
	}

	if _, err := conn.ExecContext(ctx, s.getCreateTableQuery()); err != nil {
		return fmt.Errorf("failed to create table: %w", err)
	}

	if _, err := conn.ExecContext(ctx, "INSERT INTO "+s.tableName+" SELECT * FROM source."+s.tableName); err != nil {
		return fmt.Errorf("failed to copy data: %w", err)
	}

	if err := s.copyIndexes(ctx, conn); err != nil {
		s.logger.Error(err, "failed to copy indexes")
	}

	if _, err := conn.ExecContext(ctx, "DETACH DATABASE source"); err != nil {
		s.logger.Error(err, "failed to detach source database")
	}
	return nil
}

// copyIndexes recreates the indexes of the attached source table in the in-memory database,
// since INSERT ... SELECT copies only the rows
func (s *sqliteHelper) copyIndexes(ctx context.Context, conn *sql.Conn) error {
	rows, err := conn.QueryContext(ctx,
		"SELECT sql FROM source.sqlite_master WHERE type = 'index' AND tbl_name = ? AND sql IS NOT NULL", s.tableName)
	if err != nil {
		return fmt.Errorf("failed to read source indexes: %w", err)
	}
	var statements []string
	for rows.Next() {
		var statement string
		if err := rows.Scan(&statement); err != nil {
			return errors.Join(fmt.Errorf("failed to read source index: %w", err), rows.Close())
		}
		statements = append(statements, statement)
	}
	if err := errors.Join(rows.Err(), rows.Close()); err != nil {
		return fmt.Errorf("failed to read source indexes: %w", err)
	}

	for _, statement := range statements {
		if _, err := conn.ExecContext(ctx, statement); err != nil {
			return fmt.Errorf("failed to create index (%s): %w", statement, err)
		}
	}
	return nil
}

// ensurePromptHashIndex creates the prompt hash index unless prompt lookups already use an index
func (s *sqliteHelper) ensurePromptHashIndex() error {
	indexed, err := s.promptLookupUsesIndex()
	if err != nil || indexed {
		return err
	}
	if _, err := s.db.Exec(s.getCreatePromptHashIndexQuery()); err != nil {
		return fmt.Errorf("failed to create prompt hash index: %w", err)
	}
	return nil
}

// promptLookupUsesIndex asks the query planner rather than inspecting the indexes,
// since an index on the prompt hash can still be unusable, e.g. a partial one or one with another collation
func (s *sqliteHelper) promptLookupUsesIndex() (bool, error) {
	rows, err := s.db.Query("EXPLAIN QUERY PLAN " + s.getPromptQuery(""))
	if err != nil {
		return false, fmt.Errorf("failed to get the prompt lookup plan: %w", err)
	}
	usesIndex := false
	for rows.Next() {
		var id, parent, notUsed int
		var detail string
		if err := rows.Scan(&id, &parent, &notUsed, &detail); err != nil {
			return false, errors.Join(fmt.Errorf("failed to read the prompt lookup plan: %w", err), rows.Close())
		}
		usesIndex = usesIndex || strings.HasPrefix(detail, "SEARCH")
	}
	if err := errors.Join(rows.Err(), rows.Close()); err != nil {
		return false, fmt.Errorf("failed to read the prompt lookup plan: %w", err)
	}
	return usesIndex, nil
}

// rowidSelectsRecord reports whether rowid selects a single record without a scan. It does not in a view,
// in a WITHOUT ROWID table, or if a column has that name. An id may be neither unique nor indexed.
func (s *sqliteHelper) rowidSelectsRecord() bool {
	var id, parent, notUsed int
	var detail string
	// only a table is searched under the alias, the plan of a view names the tables it reads
	err := s.db.QueryRow("EXPLAIN QUERY PLAN SELECT 1 FROM "+s.tableName+" AS records WHERE rowid=0").
		Scan(&id, &parent, &notUsed, &detail)
	return err == nil && strings.HasPrefix(detail, "SEARCH records USING INTEGER PRIMARY KEY")
}

// closeDB closes the database and releases its in-memory copy and length index, if any
func (s *sqliteHelper) closeDB() {
	if s.db != nil {
		if err := s.db.Close(); err != nil {
			s.logger.Error(err, "failed to close database")
		}
		s.db = nil
	}
	if s.memDBName != "" {
		memdb.Delete(s.memDBName)
		s.memDBName = ""
	}
	s.byLengthMu.Lock()
	s.byLength = nil
	s.byLengthMu.Unlock()
}

func (s *sqliteHelper) verifyDB() error {
	rows, err := s.db.Query("PRAGMA table_info(" + s.tableName + ");")
	if err != nil {
		return fmt.Errorf("failed to query table info for `%s`: %w", s.tableName, err)
	}
	defer func() {
		if cerr := rows.Close(); cerr != nil {
			s.logger.Error(cerr, "failed to close rows after querying table info")
		}
	}()

	expectedColumns := map[string]string{
		idCol:         idColType,
		promptHashCol: promptHashColType,
		genTokensCol:  genTokensColType,
		nGenTokensCol: nGenTokensColType,
	}

	columnsFound := make(map[string]bool)

	var (
		columnName string
		columnType string
		cid        int
		notnull    int
		dfltValue  interface{}
		pk         int
	)

	for rows.Next() {
		err := rows.Scan(&cid, &columnName, &columnType, &notnull, &dfltValue, &pk)
		if err != nil {
			return fmt.Errorf("failed to scan table info row: %w", err)
		}
		if expectedType, exists := expectedColumns[columnName]; exists {
			if columnType != expectedType {
				return fmt.Errorf("column %s has incorrect type: expected %s, got %s", columnName, expectedType, columnType)
			}
			columnsFound[columnName] = true
		}
	}

	for col := range expectedColumns {
		if !columnsFound[col] {
			return fmt.Errorf("missing expected column in %s table: %s", s.tableName, col)
		}
	}

	if s.validateContent {
		return s.validateRecords()
	}
	return nil
}

// validateRecords parses the gen_tokens of every record, so a malformed record fails
// startup whatever its position in the table
func (s *sqliteHelper) validateRecords() error {
	rows, err := s.db.Query("SELECT " + idCol + ", " + genTokensCol + " FROM " + s.tableName + ";")
	if err != nil {
		return fmt.Errorf("failed to query records: %w", err)
	}
	defer func() {
		if cerr := rows.Close(); cerr != nil {
			s.logger.Error(cerr, "failed to close rows after validating records")
		}
	}()

	for rows.Next() {
		var id int64
		var responseJSON string
		if err := rows.Scan(&id, &responseJSON); err != nil {
			return fmt.Errorf("failed to scan row: %w", err)
		}
		if _, err := parseGenTokens(responseJSON); err != nil {
			return fmt.Errorf("record with %s %d: %w", idCol, id, err)
		}
	}
	return rows.Err()
}

func (s *sqliteHelper) getRecordsCount() (int, error) {
	var count int
	err := s.db.QueryRow("SELECT COUNT(" + promptHashCol + ") FROM " + s.tableName + ";").Scan(&count)
	if err != nil {
		return 0, fmt.Errorf("failed to query database: %w", err)
	}
	return count, nil
}

// query runs a SQL query which retrieves response tokens as an array of strings
// returns multiple responses
func (s *sqliteHelper) query(query string) ([]api.Tokenized, error) {
	rows, err := s.db.Query(query)
	if err != nil {
		s.logger.Error(err, "failed to query database. Ensure dataset file is still valid. Will generate random tokens instead.")
		return nil, err
	}
	defer func() {
		if cerr := rows.Close(); cerr != nil {
			s.logger.Error(cerr, "failed to close rows after query")
			if err == nil {
				err = cerr
			} else {
				err = errors.Join(err, cerr)
			}
		}
	}()
	return unmarshalAllRecords(rows)
}

func unmarshalAllRecords(rows *sql.Rows) ([]api.Tokenized, error) {
	var responses []api.Tokenized

	for rows.Next() {
		var responseJSON string
		if err := rows.Scan(&responseJSON); err != nil {
			return nil, fmt.Errorf("failed to scan row: %w", err)
		}

		tokens, err := parseGenTokens(responseJSON)
		if err != nil {
			return nil, err
		}
		responses = append(responses, tokens)
	}
	return responses, nil
}

// errGenTokensFormat describes the gen_tokens format the simulator reads
var errGenTokensFormat = errors.New(genTokensCol + " must be an object with exactly the keys Tokens and Strings, both arrays")

// parseGenTokens parses a gen_tokens value. json.Unmarshal into api.Tokenized alone would accept
// unknown or missing keys and return an empty response, so the keys are checked here.
func parseGenTokens(responseJSON string) (api.Tokenized, error) {
	var record struct {
		Tokens  *[]uint32
		Strings *[]string
	}
	decoder := json.NewDecoder(strings.NewReader(responseJSON))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&record); err != nil {
		return api.Tokenized{}, fmt.Errorf("failed to unmarshal tokens JSON: %w: %w", errGenTokensFormat, err)
	}
	if _, err := decoder.Token(); !errors.Is(err, io.EOF) {
		return api.Tokenized{}, fmt.Errorf("failed to unmarshal tokens JSON: %w: data after the object", errGenTokensFormat)
	}
	if record.Tokens == nil || record.Strings == nil {
		return api.Tokenized{}, fmt.Errorf("failed to unmarshal tokens JSON: %w: Tokens or Strings is missing or null",
			errGenTokensFormat)
	}
	tokens := api.Tokenized{Tokens: *record.Tokens, Strings: *record.Strings}
	if len(tokens.Tokens) != len(tokens.Strings) {
		return tokens, fmt.Errorf("%s must have Tokens and Strings arrays of the same length, got %d tokens and %d strings",
			genTokensCol, len(tokens.Tokens), len(tokens.Strings))
	}
	return tokens, nil
}

func (s *sqliteHelper) buildQuery(where string) string {
	return "SELECT " + genTokensCol + " FROM " + s.tableName + " WHERE " + where
}

func (s *sqliteHelper) getResponsesForPrompt(promptHashHex string) ([]api.Tokenized, error) {
	return s.query(s.getPromptQuery(promptHashHex))
}

func (s *sqliteHelper) getPromptQuery(promptHashHex string) string {
	return s.buildQuery(promptHashCol + "=X'" + promptHashHex + "'")
}

// getResponsesForLen returns the response of a random record of length maxLen, or of at most maxLen
// if isExact is false, and no response if there is no such record
func (s *sqliteHelper) getResponsesForLen(maxLen int, isExact bool, random *common.Random) ([]api.Tokenized, error) {
	index, err := s.getLengthIndex()
	if err != nil {
		return nil, err
	}
	limit := float64(maxLen)
	to := sort.Search(len(index), func(i int) bool { return index[i].length > limit })
	if isExact {
		from := sort.Search(to, func(i int) bool { return index[i].length == limit })
		return s.readRandomResponse(index[from:to], random, nGenTokensCol+"=?", maxLen)
	}
	return s.readRandomResponse(index[:to], random, nGenTokensCol+"<=?", maxLen)
}

func (s *sqliteHelper) getRandomResponse(random *common.Random) ([]api.Tokenized, error) {
	index, err := s.getLengthIndex()
	if err != nil {
		return nil, err
	}
	// not TRUE, which SQLite reads as a column if the table has one of that name
	return s.readRandomResponse(index, random, "1")
}

// readRandomResponse returns the response of a random one of the records, which are those that match the
// condition, and no response if there are none
func (s *sqliteHelper) readRandomResponse(records []indexedRecord, random *common.Random, condition string,
	args ...any) ([]api.Tokenized, error) {
	if len(records) == 0 {
		return nil, nil
	}
	selected := random.RandomInt(0, len(records)-1)
	if s.hasRowid {
		condition, args = "rowid=?", []any{records[selected].rowid}
	} else {
		// scans the table up to the selected record
		condition, args = condition+" LIMIT 1 OFFSET ?", append(args, selected)
	}
	var responseJSON string
	if err := s.db.QueryRow(s.buildQuery(condition), args...).Scan(&responseJSON); err != nil {
		return nil, fmt.Errorf("failed to read the selected record, ensure the dataset did not change: %w", err)
	}
	tokens, err := parseGenTokens(responseJSON)
	return []api.Tokenized{tokens}, err
}

// getLengthIndex returns all records in order of length, then rowid. The first prompt that is not in the
// dataset builds the index, since that scans the whole table. Concurrent prompts wait for the same scan,
// and the next prompt retries a failed one.
func (s *sqliteHelper) getLengthIndex() ([]indexedRecord, error) {
	s.byLengthMu.Lock()
	defer s.byLengthMu.Unlock()
	if s.byLength != nil {
		return s.byLength, nil
	}

	rowid := "0"
	if s.hasRowid {
		rowid = "rowid"
	}
	// 9e999 is infinity
	rows, err := s.db.Query("SELECT iif(typeof(n_gen_tokens) IN ('integer', 'real'), n_gen_tokens, 9e999), " +
		rowid + " FROM " + s.tableName)
	if err != nil {
		return nil, fmt.Errorf("failed to read the response lengths: %w", err)
	}
	index := []indexedRecord{}
	for rows.Next() {
		var record indexedRecord
		if err := rows.Scan(&record.length, &record.rowid); err != nil {
			return nil, errors.Join(fmt.Errorf("failed to read a response length: %w", err), rows.Close())
		}
		index = append(index, record)
	}
	if err := errors.Join(rows.Err(), rows.Close()); err != nil {
		return nil, fmt.Errorf("failed to read the response lengths: %w", err)
	}
	// ORDER BY needs a temporary file for a large table, which fails on a read-only file system
	slices.SortFunc(index, func(a, b indexedRecord) int {
		return cmp.Or(cmp.Compare(a.length, b.length), cmp.Compare(a.rowid, b.rowid))
	})
	s.logger.V(logging.INFO).Info("Dataset indexed by response length", "records count", len(index))
	s.byLength = index
	return index, nil
}

func (s *sqliteHelper) getCreateTableQuery() string {
	return fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s (
		id INTEGER PRIMARY KEY,
		prompt_hash BLOB NOT NULL,
		gen_tokens JSON NOT NULL,
		n_gen_tokens INTEGER NOT NULL
	)`, s.tableName)
}

// the index name is quoted, since the table name it embeds may be a quoted identifier
func (s *sqliteHelper) getCreatePromptHashIndexQuery() string {
	name := strings.ReplaceAll("idx_"+s.tableName+"_"+promptHashCol, `"`, `""`)
	return fmt.Sprintf(`CREATE INDEX "%s" ON %s (%s)`, name, s.tableName, promptHashCol)
}

func (s *sqliteHelper) getInsertQuery() string {
	return fmt.Sprintf(`INSERT INTO  %s (prompt_hash, gen_tokens, n_gen_tokens) 
        VALUES (?, ?, ?)`, s.tableName)
}
