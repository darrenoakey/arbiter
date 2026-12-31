package main

import (
	"os"
	"os/exec"
)

// Explicitly own both ends; exec.Cmd's Pipe helpers retain hidden child
// ends until Start. No pre-admission/partial allocation descriptor leak.
type nativeOwnedPipes struct {
	stdin, stdout, stderr *os.File
	children              []*os.File
	handedOff             bool
}

func newNativeOwnedPipes(cmd *exec.Cmd) (*nativeOwnedPipes, error) {
	p := &nativeOwnedPipes{}
	fail := func(err error) (*nativeOwnedPipes, error) { p.closeBeforeStart(); return nil, err }
	r, w, e := os.Pipe()
	if e != nil {
		return fail(e)
	}
	p.children = append(p.children, r)
	p.stdin = w
	cmd.Stdin = r
	r, w, e = os.Pipe()
	if e != nil {
		return fail(e)
	}
	p.stdout = r
	p.children = append(p.children, w)
	cmd.Stdout = w
	r, w, e = os.Pipe()
	if e != nil {
		return fail(e)
	}
	p.stderr = r
	p.children = append(p.children, w)
	cmd.Stderr = w
	return p, nil
}
func (p *nativeOwnedPipes) closeBeforeStart() {
	for _, f := range p.children {
		_ = f.Close()
	}
	p.children = nil
	if !p.handedOff {
		for _, f := range []*os.File{p.stdin, p.stdout, p.stderr} {
			if f != nil {
				_ = f.Close()
			}
		}
	}
}
func (p *nativeOwnedPipes) started() { p.handedOff = true; p.closeBeforeStart() }
