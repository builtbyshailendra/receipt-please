package engine

// Costs is a formula for the time that a step takes. It learns from every real step.
//
// A step costs something by itself. Each token costs something on top, and more so if it has to look back at a long text. Working out the
// next word costs extra.
type Costs struct {
	Base  float64 `json:"base"`  // seconds for a step
	Token float64 `json:"token"` // for each token
	Look  float64 `json:"look"`  // for each token, and each token before it
	Ask   float64 `json:"ask"`   // for each next word

	a     [4][4]float64
	b     [4]float64
	steps int
}

func features(parts []Part) (f [4]float64) {
	f[0] = 1
	for _, x := range parts {
		n := float64(x.Tokens)
		f[1] += n
		f[2] += n * (float64(x.From) + (n+1)/2)
		if x.Asks {
			f[3]++
		}
	}
	return f
}

// Of is what one part adds to a step.
func (c *Costs) Of(x Part) float64 {
	f := features([]Part{x})
	return c.Token*f[1] + c.Look*f[2] + c.Ask*f[3]
}

// Step is the time that a step should take.
func (c *Costs) Step(parts []Part) float64 {
	t := c.Base
	for _, x := range parts {
		t += c.Of(x)
	}
	return t
}

// Learn compares the formula with a real step and corrects it. Older steps count less and less.
func (c *Costs) Learn(parts []Part, seconds float64) {
	c.steps++
	if seconds <= 0 || c.steps > 200 && seconds > 4*c.Step(parts) { // the computer did something else in between
		return
	}
	f := features(parts)
	const forget = 0.999
	// An error of a tenth is equally bad for a short step and a long one. (Dividing by the real time instead of the expected one would
	// give more weight to the steps that happened to be fast, and the formula would always be too low.)
	should := seconds
	if c.steps > 30 {
		should = c.Step(parts)
	}
	weight := 1 / (should * should)
	for i := range 4 {
		for j := range 4 {
			c.a[i][j] = c.a[i][j]*forget + weight*f[i]*f[j]
		}
		c.b[i] = c.b[i]*forget + weight*f[i]*seconds
	}
	x := [4]*float64{&c.Base, &c.Token, &c.Look, &c.Ask}
	for range 50 { // least squares, one number after the other. None may get below zero
		for i := range 4 {
			if c.a[i][i] == 0 {
				continue
			}
			rest := c.b[i]
			for j := range 4 {
				if j != i {
					rest -= c.a[i][j] * *x[j]
				}
			}
			*x[i] = max(0, rest/c.a[i][i])
		}
	}
}
