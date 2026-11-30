"use client";

import { useCallback, useRef, useState } from "react";
import Scene from "./three/Scene";
import { pageRoad, type RoadSection } from "./three/road";
import type { Ctx } from "./three/stage";
import { useScrollProgress } from "./useScrollProgress";

// Effect 2, the 3D page flythrough.
export default function Flythrough({ sections }: { sections: RoadSection[] }) {
  const section = useRef<HTMLElement>(null);
  const [i, setI] = useState(0);
  const progress = useScrollProgress(section, p => setI(Math.round(p * (sections.length - 1))));
  const setup = useCallback((c: Ctx) => pageRoad(progress, sections)(c), [progress, sections]);

  return (
    <section ref={section} className="road" style={{ height: `${sections.length * 95}vh`, backgroundColor: sections[i].sky }} aria-label="From a blood count to a follow-up">
      <div className="road-sticky">
        <Scene setup={setup} className="road-scene" />
        <p className="road-chip">
          <span className="data">{i + 1} / {sections.length}</span> {sections[i].title}
        </p>
      </div>
      <ol className="sr-only">
        {sections.map(s => <li key={s.title}>{s.title}. {s.stats.map(([b, t]) => `${b}: ${t}`).join(". ")}.</li>)}
      </ol>
    </section>
  );
}
