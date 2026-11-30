"use client";

import { useCallback, useRef, useState } from "react";
import Scene from "./three/Scene";
import type { Ctx } from "./three/stage";
import { TUBE_LABELS, tubeFlip } from "./three/tube";
import { useScrollProgress } from "./useScrollProgress";

// Effect 6, the 3D product flip: one tube of blood, three numbers. Each turn swaps the label and the room's colour.
export default function TubeFlip() {
  const section = useRef<HTMLElement>(null);
  const progress = useScrollProgress(section);
  const [i, setI] = useState(0);
  const setup = useCallback((c: Ctx) => tubeFlip(progress, setI)(c), [progress]);
  const label = TUBE_LABELS[i];

  return (
    <section ref={section} className="tube print:hidden" style={{ backgroundColor: label.bg }} aria-labelledby="tube-title">
      <div className="tube-sticky">
        <p className="tube-giant display" aria-hidden="true">{label.code}</p>
        <Scene setup={setup} className="tube-scene" />
        <div className="tube-copy">
          <h2 id="tube-title" className="display">One tube. Three numbers.</h2>
          <p className="tube-name">{label.name}: <span className="data">{label.value} {label.unit}</span> in this example</p>
          <p>{label.note}</p>
          <p className="tube-step" aria-hidden="true">{TUBE_LABELS.map((l, k) => <span key={l.code} data-on={k === i} />)}</p>
        </div>
        <ul className="sr-only">
          {TUBE_LABELS.map(l => <li key={l.code}>{l.name}, example {l.value} {l.unit}. {l.note}</li>)}
        </ul>
      </div>
    </section>
  );
}
