"use client";

import { useCallback, useRef, useState } from "react";
import Scene from "./three/Scene";
import type { Ctx } from "./three/stage";
import { warpTunnel } from "./three/tunnel";
import { useScrollProgress } from "./useScrollProgress";

// Effect 7, the hyperspace tunnel: scroll to fly through the facts. The headline in the middle changes with the depth.
export default function Tunnel({ tiles, lines, skipTo, skipLabel }: { tiles: [string, string][]; lines: string[]; skipTo: string; skipLabel: string }) {
  const section = useRef<HTMLElement>(null);
  const [i, setI] = useState(0);
  const progress = useScrollProgress(section, p => setI(Math.min(lines.length - 1, Math.floor(p * lines.length * 0.999))));
  // the tiles are a module-level constant in the caller, so the scene is built once
  const setup = useCallback((c: Ctx) => warpTunnel(progress, tiles)(c), [progress, tiles]);

  return (
    <section ref={section} className="tunnel">
      <div className="tunnel-sticky">
        <Scene setup={setup} className="tunnel-scene" />
        <div className="tunnel-center">
          <p key={i} className="display tunnel-line">{lines[i]}</p>
          <a href={skipTo} className="btn-solid">{skipLabel}</a>
        </div>
        <ul className="sr-only">{lines.map(l => <li key={l}>{l}</li>)}</ul>
      </div>
    </section>
  );
}
