"use client";

import { useCallback, useRef } from "react";
import Scene from "./three/Scene";
import { cellPit } from "./three/cells";
import type { Ctx } from "./three/stage";

// Effect 3, object momentum.
export default function CellPit() {
  const palette = useRef(0);
  const setup = useCallback((c: Ctx) => cellPit(palette)(c), []);
  return <Scene setup={setup} className="pit-scene" fallback="Red blood cells are small discs, thick at the rim and thin in the middle." />;
}
