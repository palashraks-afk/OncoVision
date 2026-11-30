"use client";

import { useEffect, useRef, useState } from "react";
import { mountScene, type Ctx, type SceneApi } from "./stage";

export default function Scene({ setup, className, fallback }: { setup: (c: Ctx) => SceneApi | Promise<SceneApi>; className?: string; fallback?: string }) {
  const host = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!host.current) return;
    return mountScene(host.current, setup, () => setFailed(true));
  }, [setup]);

  return (
    <div ref={host} className={`scene ${className || ""}`}>
      {failed && <p className="scene-fallback">{fallback || "This 3D view needs a browser with graphics acceleration."}</p>}
    </div>
  );
}
