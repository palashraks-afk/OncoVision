"use client";

import { useRef, type RefObject } from "react";
import { sectionProgress, useFrameWhileVisible } from "./hooks";

/** Keeps a ref updated with how far a tall section has been scrolled, and tells the caller when it moves. */
export function useScrollProgress(section: RefObject<HTMLElement | null>, onChange?: (p: number) => void) {
  const progress = useRef(0);
  const last = useRef(-1);
  useFrameWhileVisible(section, () => {
    if (!section.current) return;
    const p = sectionProgress(section.current);
    progress.current = p;
    if (Math.abs(p - last.current) > 0.0004) {
      last.current = p;
      onChange?.(p);
    }
  });
  return progress;
}
