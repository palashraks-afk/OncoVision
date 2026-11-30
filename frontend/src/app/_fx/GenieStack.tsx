"use client";

import { useCallback, useRef } from "react";
import Scene from "./three/Scene";
import { genieStack, type GenieCard } from "./three/genie";
import type { Ctx } from "./three/stage";
import { useScrollProgress } from "./useScrollProgress";

// Effect 5, the genie scroll. The same words are also in a plain list for screen readers and for browsers without 3D.
export default function GenieStack({ cards }: { cards: GenieCard[] }) {
  const section = useRef<HTMLDivElement>(null);
  const progress = useScrollProgress(section);
  const setup = useCallback((c: Ctx) => genieStack(progress, cards)(c), [progress, cards]);

  return (
    <div ref={section} className="genie" style={{ height: `${cards.length * 100 + 40}vh` }}>
      <div className="genie-sticky">
        <Scene setup={setup} className="genie-scene" />
      </div>
      <ol className="sr-only">
        {cards.map(c => <li key={c.title}>{c.kicker}: {c.big}. {c.title}. {c.body}</li>)}
      </ol>
    </div>
  );
}
