//go:build !linux

package main

import (
	"fmt"
	"os"
)

func main() { fmt.Fprintln(os.Stderr, "NInfer worker requires Linux managed service"); os.Exit(1) }
