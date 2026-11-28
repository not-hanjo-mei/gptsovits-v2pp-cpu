// v2pp is the user-facing command line tool for the
// gptsovits-v2pp-cpu inference engine. It wraps the engine host
// (tts_host, a stdin/stdout JSON-lines process) with three
// subcommands:
//
//	v2pp say    one-shot synthesis to a wav file
//	v2pp serve  OpenAI-compatible speech API over HTTP
//	v2pp root   assemble an engine root directory from converted assets
//
// Standard library only.
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
)

// hostEngineArgs holds the engine-selection arguments passed to
// tts_host. It is a standalone variable so that when tts_host
// drops its --engine flag, emptying this slice is the only
// change needed here.
var hostEngineArgs = []string{"--engine", "free"}

// ---------------------------------------------------------------------------
// tts_host process handling
// ---------------------------------------------------------------------------

// hostResult is the subset of one tts_host result line that the
// CLI acts on. An "error" line carries only Error.
type hostResult struct {
	File      string   `json:"file"`
	DurationS float64  `json:"duration_s"`
	ElapsedMs int64    `json:"elapsed_ms"`
	Steps     int      `json:"steps"`
	TagUsed   string   `json:"tag_used"`
	Notes     []string `json:"notes"`
	Error     string   `json:"error"`
}

type hostProc struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	reader *bufio.Reader
}

func startHost(bin, root, outdir string) (*hostProc, error) {
	if err := os.MkdirAll(outdir, 0o755); err != nil {
		return nil, err
	}
	args := []string{"--root", root}
	args = append(args, hostEngineArgs...)
	args = append(args, "--outdir", outdir)
	cmd := exec.Command(bin, args...)
	cmd.Stderr = os.Stderr
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start tts_host: %w", err)
	}
	return &hostProc{cmd: cmd, stdin: stdin, reader: bufio.NewReaderSize(stdout, 1<<20)}, nil
}

// request writes one JSON request line and reads one result line.
func (h *hostProc) request(req map[string]any) (*hostResult, error) {
	line, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	if _, err := h.stdin.Write(append(line, '\n')); err != nil {
		return nil, fmt.Errorf("write to tts_host: %w", err)
	}
	resp, err := h.reader.ReadBytes('\n')
	if err != nil {
		return nil, fmt.Errorf("read from tts_host: %w", err)
	}
	var r hostResult
	if err := json.Unmarshal(resp, &r); err != nil {
		return nil, fmt.Errorf("bad tts_host reply %q: %w", strings.TrimSpace(string(resp)), err)
	}
	return &r, nil
}

// close ends the host by closing its stdin (the host exits on EOF).
func (h *hostProc) close() {
	h.stdin.Close()
	h.cmd.Wait()
}

func (h *hostProc) kill() {
	h.stdin.Close()
	if h.cmd.Process != nil {
		h.cmd.Process.Kill()
	}
	h.cmd.Wait()
}

// findHost locates the tts_host binary: explicit flag, then the
// V2PP_TTS_HOST environment variable, then PATH, then the usual
// build directories next to this binary and in the working tree.
func findHost(flagVal string) (string, error) {
	if flagVal != "" {
		return flagVal, nil
	}
	if v := os.Getenv("V2PP_TTS_HOST"); v != "" {
		return v, nil
	}
	if p, err := exec.LookPath("tts_host"); err == nil {
		return p, nil
	}
	var candidates []string
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Dir(exe)
		candidates = append(candidates,
			filepath.Join(dir, "tts_host"),
			filepath.Join(dir, "..", "build", "tts_host"),
			filepath.Join(dir, "..", "build-m1", "tts_host"))
	}
	candidates = append(candidates, "build/tts_host", "build-m1/tts_host")
	for _, c := range candidates {
		if info, err := os.Stat(c); err == nil && !info.IsDir() && info.Mode()&0o111 != 0 {
			return c, nil
		}
	}
	return "", fmt.Errorf("tts_host not found: pass --host, set V2PP_TTS_HOST, or build it (cmake --build build --target tts_host)")
}

func absPath(p string) string {
	if abs, err := filepath.Abs(p); err == nil {
		return abs
	}
	return p
}

// ---------------------------------------------------------------------------
// v2pp say
// ---------------------------------------------------------------------------

func cmdSay(args []string) error {
	fs := flag.NewFlagSet("say", flag.ContinueOnError)
	root := fs.String("root", "", "engine root directory (required)")
	out := fs.String("out", "", "output wav file (required)")
	voice := fs.String("voice", "neutral1", "reference pack tag to speak with")
	seed := fs.Int64("seed", 42, "sampling seed")
	greedy := fs.Bool("greedy", false, "greedy decoding instead of sampling")
	refWav := fs.String("ref-wav", "", "reference wav: extract the voice at runtime instead of using --voice")
	refText := fs.String("ref-text", "", "transcript of --ref-wav")
	refLang := fs.String("ref-lang", "zh", "language of --ref-text: zh or en")
	hostBin := fs.String("host", "", "path to the tts_host binary")
	if err := fs.Parse(args); err != nil {
		return err
	}
	text := strings.Join(fs.Args(), " ")
	if *root == "" {
		return fmt.Errorf("--root is required")
	}
	if *out == "" {
		return fmt.Errorf("--out is required")
	}
	if text == "" {
		return fmt.Errorf("no text to synthesize")
	}
	if *refWav != "" && *refText == "" {
		return fmt.Errorf("--ref-text is required with --ref-wav")
	}
	bin, err := findHost(*hostBin)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp("", "v2pp-say-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	host, err := startHost(bin, *root, tmp)
	if err != nil {
		return err
	}
	defer host.close()

	req := map[string]any{"text": text, "seed": *seed}
	if *refWav != "" {
		req["ref_wav"] = absPath(*refWav)
		req["ref_text"] = *refText
		req["ref_lang"] = *refLang
	} else {
		req["tag"] = *voice
	}
	if *greedy {
		req["greedy"] = true
	}
	res, err := host.request(req)
	if err != nil {
		return err
	}
	if res.Error != "" {
		return fmt.Errorf("tts_host: %s", res.Error)
	}
	if res.File == "" {
		return fmt.Errorf("tts_host returned no file (notes: %s)", strings.Join(res.Notes, "; "))
	}
	if err := copyFile(res.File, *out); err != nil {
		return err
	}
	fmt.Printf("%s  %.2fs  tag=%s  elapsed=%dms\n", *out, res.DurationS, res.TagUsed, res.ElapsedMs)
	return nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	if dir := filepath.Dir(dst); dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	out, err := os.OpenFile(dst, os.O_CREATE|os.O_TRUNC|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		return err
	}
	return out.Close()
}

// ---------------------------------------------------------------------------
// v2pp serve
// ---------------------------------------------------------------------------

type server struct {
	mu     sync.Mutex
	host   *hostProc
	bin    string
	root   string
	outdir string
}

// synth runs one request against the resident host. The host
// protocol is strictly one request line in, one result line out,
// so the whole exchange is serialized. If the host died, it is
// restarted once and the request retried once.
func (s *server) synth(text, voice string) (*hostResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		if s.host == nil {
			h, err := startHost(s.bin, s.root, s.outdir)
			if err != nil {
				return nil, err
			}
			s.host = h
		}
		res, err := s.host.request(map[string]any{"text": text, "tag": voice, "seed": 42})
		if err == nil {
			return res, nil
		}
		lastErr = err
		s.host.kill()
		s.host = nil
	}
	return nil, fmt.Errorf("tts_host failed after a restart: %w", lastErr)
}

type speechRequest struct {
	Model          string  `json:"model"`
	Input          string  `json:"input"`
	Voice          string  `json:"voice"`
	ResponseFormat string  `json:"response_format"`
	Speed          float64 `json:"speed"` // accepted, ignored: the engine has no speed input
}

func writeAPIError(w http.ResponseWriter, status int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{"message": msg, "type": "invalid_request_error"},
	})
}

func (s *server) handleSpeech(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeAPIError(w, http.StatusMethodNotAllowed, "POST only")
		return
	}
	var req speechRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&req); err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid JSON body: "+err.Error())
		return
	}
	if strings.TrimSpace(req.Input) == "" {
		writeAPIError(w, http.StatusBadRequest, "input is required")
		return
	}
	format := req.ResponseFormat
	if format == "" {
		format = "wav"
	}
	if format != "wav" && format != "pcm" {
		writeAPIError(w, http.StatusBadRequest,
			"unsupported response_format "+format+": only wav and pcm are supported")
		return
	}
	voice := req.Voice
	if voice == "" {
		voice = "neutral1"
	}
	// Note: req.Speed is deliberately not forwarded. The engine
	// has no speed input, and tts_host records a note for any
	// request carrying one, which would fail the notes check.
	res, err := s.synth(req.Input, voice)
	if err != nil {
		writeAPIError(w, http.StatusBadGateway, err.Error())
		return
	}
	if res.Error != "" {
		writeAPIError(w, http.StatusBadGateway, "tts_host: "+res.Error)
		return
	}
	if len(res.Notes) > 0 {
		writeAPIError(w, http.StatusBadGateway, "tts_host notes: "+strings.Join(res.Notes, "; "))
		return
	}
	if res.File == "" {
		writeAPIError(w, http.StatusBadGateway, "tts_host returned no file")
		return
	}
	data, err := os.ReadFile(res.File)
	os.Remove(res.File)
	if err != nil {
		writeAPIError(w, http.StatusBadGateway, "read synthesis output: "+err.Error())
		return
	}
	if format == "pcm" {
		pcm, err := wavDataChunk(data)
		if err != nil {
			writeAPIError(w, http.StatusBadGateway, err.Error())
			return
		}
		w.Header().Set("Content-Type", "audio/L16")
		w.Write(pcm)
		return
	}
	w.Header().Set("Content-Type", "audio/wav")
	w.Write(data)
}

// wavDataChunk returns the raw sample bytes of a RIFF/WAVE file
// (the content of its data chunk, s16le for this engine).
func wavDataChunk(wav []byte) ([]byte, error) {
	if len(wav) < 12 || string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
		return nil, fmt.Errorf("synthesis output is not a wav file")
	}
	for off := 12; off+8 <= len(wav); {
		size := int(binary.LittleEndian.Uint32(wav[off+4 : off+8]))
		if string(wav[off:off+4]) == "data" {
			end := off + 8 + size
			if end > len(wav) {
				end = len(wav)
			}
			return wav[off+8 : end], nil
		}
		off += 8 + size + (size & 1)
	}
	return nil, fmt.Errorf("synthesis output has no data chunk")
}

func cmdServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	root := fs.String("root", "", "engine root directory (required)")
	addr := fs.String("addr", ":8080", "listen address")
	hostBin := fs.String("host", "", "path to the tts_host binary")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *root == "" {
		return fmt.Errorf("--root is required")
	}
	bin, err := findHost(*hostBin)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp("", "v2pp-serve-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	s := &server{bin: bin, root: *root, outdir: tmp}

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/audio/speech", s.handleSpeech)
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"object":"list","data":[{"id":"gpt-sovits-v2pp","object":"model"}]}`)
	})
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		io.WriteString(w, "ok")
	})
	fmt.Fprintf(os.Stderr, "v2pp serve: root=%s host=%s listening on %s\n", *root, bin, *addr)
	return http.ListenAndServe(*addr, mux)
}

// ---------------------------------------------------------------------------
// v2pp root
// ---------------------------------------------------------------------------

// copyPath copies a file or directory tree, dereferencing
// symlinks so the assembled root is self-contained.
func copyPath(src, dst string) error {
	info, err := os.Stat(src) // Stat follows symlinks
	if err != nil {
		return err
	}
	if info.IsDir() {
		if err := os.MkdirAll(dst, 0o755); err != nil {
			return err
		}
		entries, err := os.ReadDir(src)
		if err != nil {
			return err
		}
		for _, e := range entries {
			if err := copyPath(filepath.Join(src, e.Name()), filepath.Join(dst, e.Name())); err != nil {
				return err
			}
		}
		return nil
	}
	if !info.Mode().IsRegular() {
		return nil // sockets, devices, fifos: not assets, skip
	}
	return copyFile(src, dst)
}

// locatePiece finds one asset piece under --from: either in the
// engine layout (<from>/host/<name>, <from>/wo-packs) or flat
// (<from>/<name>, or <from> itself when marker is present).
func locatePiece(from, name, marker string) (string, bool) {
	var candidates []string
	if name == "wo-packs" {
		candidates = []string{filepath.Join(from, "wo-packs"), from}
	} else {
		candidates = []string{filepath.Join(from, "host", name), filepath.Join(from, name)}
	}
	for _, c := range candidates {
		if info, err := os.Stat(c); err == nil && info.IsDir() {
			if marker == "" {
				return c, true
			}
			if _, err := os.Stat(filepath.Join(c, marker)); err == nil {
				return c, true
			}
		}
	}
	return "", false
}

func cmdRoot(args []string) error {
	fs := flag.NewFlagSet("root", flag.ContinueOnError)
	from := fs.String("from", "", "directory holding the converted assets (required)")
	out := fs.String("out", "", "root directory to assemble (required)")
	voiceName := fs.String("voice-name", "", "register a voice under this tag (needs --ref-wav and --ref-text)")
	refWav := fs.String("ref-wav", "", "reference wav for --voice-name")
	refText := fs.String("ref-text", "", "transcript of --ref-wav")
	refLang := fs.String("ref-lang", "zh", "language of --ref-text: zh or en")
	hostBin := fs.String("host", "", "path to the tts_host binary")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *from == "" {
		return fmt.Errorf("--from is required")
	}
	if *out == "" {
		return fmt.Errorf("--out is required")
	}
	if *voiceName != "" && (*refWav == "" || *refText == "") {
		return fmt.Errorf("--voice-name needs --ref-wav and --ref-text")
	}

	// Layout the host reads, relative to the root (engine/src/main.cpp,
	// default free-engine path):
	//   wo-packs/manifest.json (+ the .npz packs)
	//   host/packed_graphs/*.onnx (+ .json sidecars)
	//   host/data/                 (g2p frontend data)
	//   host/refpacks/index.json   (tag -> {"file": ...}), *.rpk packs
	//   host/refextract/           (runtime extraction assets, optional)
	//   work/wo_graphs/w4/t2s_encoder_fp32.onnx  (GPT encoder template;
	//     the only file read from work/ on this path - the other graph
	//     templates come from host/packed_graphs, and work/folded/ is
	//     only used by the ORT and baked-vits paths)
	pieces := []struct {
		name     string
		marker   string
		required bool
	}{
		{"wo-packs", "manifest.json", true},
		{"packed_graphs", "", true},
		{"data", "", true},
		{"refpacks", "", false},
		{"refextract", "", false},
	}
	for _, p := range pieces {
		dst := filepath.Join(*out, p.name)
		if p.name != "wo-packs" {
			dst = filepath.Join(*out, "host", p.name)
		}
		src, ok := locatePiece(*from, p.name, p.marker)
		if !ok {
			if p.required {
				return fmt.Errorf("required asset piece %q not found under %s", p.name, *from)
			}
			fmt.Fprintf(os.Stderr, "v2pp root: optional piece %q not found, skipped\n", p.name)
			continue
		}
		fmt.Fprintf(os.Stderr, "v2pp root: %s -> %s\n", src, dst)
		if err := copyPath(src, dst); err != nil {
			return fmt.Errorf("copy %s: %w", p.name, err)
		}
	}
	// The GPT encoder graph template: of the whole work/wo_graphs
	// tree (one ~840 MB directory per quantization variant) the
	// default free path reads only the w4 encoder, so copy just it.
	encSrc := ""
	for _, c := range []string{
		filepath.Join(*from, "work", "wo_graphs", "w4", "t2s_encoder_fp32.onnx"),
		filepath.Join(*from, "wo_graphs", "w4", "t2s_encoder_fp32.onnx"),
	} {
		if _, err := os.Stat(c); err == nil {
			encSrc = c
			break
		}
	}
	if encSrc == "" {
		return fmt.Errorf("required asset piece %q not found under %s",
			"work/wo_graphs/w4/t2s_encoder_fp32.onnx", *from)
	}
	encDst := filepath.Join(*out, "work", "wo_graphs", "w4", "t2s_encoder_fp32.onnx")
	fmt.Fprintf(os.Stderr, "v2pp root: %s -> %s\n", encSrc, encDst)
	if err := copyPath(encSrc, encDst); err != nil {
		return fmt.Errorf("copy encoder template: %w", err)
	}
	// The host parses host/refpacks/index.json at startup; make
	// sure it exists even when the assets carried no packs.
	refpacksDir := filepath.Join(*out, "host", "refpacks")
	if err := os.MkdirAll(refpacksDir, 0o755); err != nil {
		return err
	}
	indexPath := filepath.Join(refpacksDir, "index.json")
	if _, err := os.Stat(indexPath); os.IsNotExist(err) {
		if err := os.WriteFile(indexPath, []byte("{}\n"), 0o644); err != nil {
			return err
		}
	}
	fmt.Printf("root assembled at %s\n", *out)
	if *voiceName == "" {
		return nil
	}

	// Register the voice: one host run with ref_save stores the
	// extracted pack as host/refpacks/<hash>.rpk and records it in
	// rt_index.json under the tag "rt:<hash>"; then add the
	// user-facing name for the same file to index.json (the host
	// resolves tags through index.json first, then rt_index.json).
	bin, err := findHost(*hostBin)
	if err != nil {
		return err
	}
	tmp, err := os.MkdirTemp("", "v2pp-root-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	host, err := startHost(bin, *out, tmp)
	if err != nil {
		return err
	}
	lang := *refLang
	if lang == "english" {
		lang = "en"
	} else if lang == "chinese" {
		lang = "zh"
	}
	res, err := host.request(map[string]any{
		"text": *refText, "seed": 42,
		"ref_wav": absPath(*refWav), "ref_text": *refText, "ref_lang": lang,
		"ref_save": true,
	})
	host.close()
	if err != nil {
		return err
	}
	if res.Error != "" {
		return fmt.Errorf("tts_host: %s", res.Error)
	}
	packFile, err := savedPackFile(refpacksDir, *refWav, *refText, lang)
	if err != nil {
		return err
	}
	index := map[string]json.RawMessage{}
	if data, err := os.ReadFile(indexPath); err == nil && len(data) > 0 {
		if err := json.Unmarshal(data, &index); err != nil {
			return fmt.Errorf("parse existing index.json: %w", err)
		}
	}
	entry, _ := json.Marshal(map[string]any{
		"file": packFile, "audio": filepath.Base(*refWav), "text": *refText,
	})
	index[*voiceName] = entry
	outJSON, err := json.MarshalIndent(index, "", " ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(indexPath, append(outJSON, '\n'), 0o644); err != nil {
		return err
	}
	fmt.Printf("voice %q registered (pack %s)\n", *voiceName, packFile)
	return nil
}

// savedPackFile finds the pack file a ref_save run just stored:
// rt_index.json maps "rt:<hash>" -> {"file", "audio", "text"}.
// Falls back to recomputing the host's content hash (FNV-1a over
// wav bytes, then prompt text, then language).
func savedPackFile(refpacksDir, refWav, refText, lang string) (string, error) {
	data, err := os.ReadFile(filepath.Join(refpacksDir, "rt_index.json"))
	if err == nil {
		var rt map[string]struct {
			File  string `json:"file"`
			Audio string `json:"audio"`
			Text  string `json:"text"`
		}
		if json.Unmarshal(data, &rt) == nil {
			for _, e := range rt {
				if e.Audio == filepath.Base(refWav) && e.Text == refText && e.File != "" {
					return e.File, nil
				}
			}
		}
	}
	wav, err := os.ReadFile(refWav)
	if err != nil {
		return "", err
	}
	h := uint64(1469598103934665603)
	mix := func(b []byte) {
		for _, c := range b {
			h ^= uint64(c)
			h *= 1099511628211
		}
	}
	mix(wav)
	mix([]byte(refText))
	mix([]byte(lang))
	file := fmt.Sprintf("%016x.rpk", h)
	if _, err := os.Stat(filepath.Join(refpacksDir, file)); err != nil {
		return "", fmt.Errorf("saved pack %s not found in %s", file, refpacksDir)
	}
	return file, nil
}

// ---------------------------------------------------------------------------

func usage() {
	fmt.Fprintf(os.Stderr, `v2pp - command line tool for the gptsovits-v2pp-cpu engine

usage:
  v2pp say  --root R --out out.wav [--voice neutral1] [--seed 42] [--greedy] <text>
  v2pp say  --root R --out out.wav --ref-wav ref.wav --ref-text "..." [--ref-lang en] <text>
  v2pp serve --root R [--addr :8080]
  v2pp root --from ASSETS --out ROOT [--voice-name NAME --ref-wav ref.wav --ref-text "..." [--ref-lang zh]]

run "v2pp <command> -h" for a command's flags.
`)
}

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "say":
		err = cmdSay(os.Args[2:])
	case "serve":
		err = cmdServe(os.Args[2:])
	case "root":
		err = cmdRoot(os.Args[2:])
	case "-h", "--help", "help":
		usage()
		return
	default:
		usage()
		fmt.Fprintf(os.Stderr, "v2pp: unknown command %q\n", os.Args[1])
		os.Exit(2)
	}
	if err != nil {
		if err == flag.ErrHelp {
			return
		}
		fmt.Fprintf(os.Stderr, "v2pp: %v\n", err)
		os.Exit(1)
	}
}
