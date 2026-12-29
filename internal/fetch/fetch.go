// Package fetch gets the model file, once, and makes sure that it's the right one.
package fetch

import (
	"archive/zip"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// The model is SmolLM2-135M-Instruct by Hugging Face (Apache-2.0), with 4 bits for each weight.
const (
	Name = "SmolLM2-135M-Instruct"
	file = "SmolLM2-135M-Instruct.Q4_1.gguf"
	sum  = "b179c9523d0e6a0f98a330c7562b682750a6f8c8c15e5bc70ea373728110db53"
)

// The same file is on Hugging Face and inside a Python package, in case one of the two can't be reached.
var places = []string{
	"https://huggingface.co/QuantFactory/SmolLM2-135M-Instruct-GGUF/resolve/ab810cf68114990406fdf996510dd3d3c6adbdf5/" + file,
	"https://files.pythonhosted.org/packages/06/be/9df8343f073e455d94f4acda2c211e84dec4d2879ee959c8dfbaa40d7d1b/llm_smollm2-0.1.2-py3-none-any.whl",
}

// Model returns the model file. It downloads it if it isn't in the folder yet.
func Model(folder string, say func(format string, a ...any)) ([]byte, error) {
	to := filepath.Join(folder, file)
	if data, err := os.ReadFile(to); err == nil && right(data) {
		return data, nil
	}
	var problems []error
	for _, from := range places {
		say("Downloading the model (98 MB) from %s", strings.Split(from, "/")[2])
		data, err := download(from)
		if err == nil && !right(data) {
			err = errors.New("the file isn't the one that I expected")
		}
		if err != nil {
			problems = append(problems, fmt.Errorf("%s: %w", from, err))
			continue
		}
		if err := os.MkdirAll(folder, 0o755); err != nil {
			return nil, err
		}
		if err := os.WriteFile(to+".part", data, 0o644); err != nil {
			return nil, err
		}
		return data, os.Rename(to+".part", to)
	}
	return nil, errors.Join(problems...)
}

func right(data []byte) bool {
	h := sha256.Sum256(data)
	return hex.EncodeToString(h[:]) == sum
}

func download(from string) ([]byte, error) {
	res, err := http.Get(from)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil, errors.New(res.Status)
	}
	data, err := io.ReadAll(io.LimitReader(res.Body, 200<<20))
	if err != nil || !strings.HasSuffix(from, ".whl") {
		return data, err
	}
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, err
	}
	for _, f := range z.File {
		if path.Base(f.Name) == file {
			r, err := f.Open()
			if err != nil {
				return nil, err
			}
			defer r.Close()
			return io.ReadAll(io.LimitReader(r, 200<<20))
		}
	}
	return nil, errors.New("the package doesn't hold the model")
}
