"use client";

import { useCallback, useRef, useState } from "react";
import Scene from "./three/Scene";
import { liquidReveal } from "./three/liquid";
import type { Ctx } from "./three/stage";

// Effect 1, the liquid cursor reveal, on an example report.
export default function LiquidReveal() {
  const all = useRef(false);
  const [shown, setShown] = useState(false);
  const setup = useCallback((c: Ctx) => liquidReveal(all)(c), []);

  return (
    <div>
      <div className="liquid">
        <Scene setup={setup} fallback="Example report: haemoglobin 11.2 and ferritin 18 are both low. Together that is iron-deficiency anaemia." />
      </div>
      <div className="liquid-bar">
        <p>Example report. Move your cursor or finger across it.</p>
        <button type="button" className="btn-ghost" aria-pressed={shown} onClick={() => { all.current = !all.current; setShown(all.current); }}>
          {shown ? "Hide the flags" : "Show the hidden flags"}
        </button>
      </div>
      <p className="sr-only">
        In the example, haemoglobin is 11.2 grams per decilitre and ferritin is 18 nanograms per millilitre. Both are low, which
        together is iron-deficiency anaemia. A US guideline says to find where the iron is going.
      </p>
    </div>
  );
}
