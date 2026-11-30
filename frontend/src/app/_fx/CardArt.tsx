// Drawn artwork for the carousel cards: one picture per page, built from the same few brand shapes.

export type Art = "flag" | "calendar" | "rings" | "pulse" | "sheet" | "stack" | "cells" | "cursors";

export default function CardArt({ art }: { art: Art }) {
  return (
    <svg viewBox="0 0 280 170" preserveAspectRatio="xMidYMid slice" className="card-art" aria-hidden="true">
      {art === "flag" && (
        <g>
          {[0, 1, 2, 3, 4].map(i => (
            <g key={i}>
              <rect x="26" y={22 + i * 28} width="228" height="20" rx="6" fill="currentColor" opacity={i === 2 ? 1 : 0.14} />
              <rect x="36" y={29 + i * 28} width={60 + ((i * 41) % 70)} height="6" rx="3" fill={i === 2 ? "#fff" : "currentColor"} opacity={i === 2 ? 0.95 : 0.4} />
            </g>
          ))}
          <circle cx="232" cy="88" r="17" fill="#fff" /><text x="232" y="95" textAnchor="middle" fontSize="20" fontWeight="800" fill="#b8262f">L</text>
        </g>
      )}
      {art === "calendar" && (
        <g fill="currentColor">
          {Array.from({ length: 40 }, (_, i) => <rect key={i} x={24 + (i % 10) * 24} y={30 + Math.floor(i / 10) * 30} width="18" height="22" rx="5" opacity={i < 17 ? 0.9 : 0.16} />)}
          <rect x="190" y="14" width="5" height="140" rx="2.5" fill="#ff5a5f" />
        </g>
      )}
      {art === "rings" && (
        <g fill="none" stroke="currentColor">
          {[66, 49, 32, 15].map((r, i) => <circle key={r} cx="140" cy="85" r={r} strokeWidth="11" strokeDasharray={`${r * (5.2 - i * 0.7)} 999`} strokeLinecap="round" opacity={1 - i * 0.18} transform={`rotate(${i * 74 - 90} 140 85)`} />)}
        </g>
      )}
      {art === "pulse" && (
        <g fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round">
          <path d="M8 96h58l14-44 22 82 20-104 18 92 14-26h118" strokeWidth="7" />
          <path d="M8 130h264M8 40h264" strokeWidth="1.5" opacity=".3" />
        </g>
      )}
      {art === "sheet" && (
        <g>
          <rect x="74" y="14" width="132" height="170" rx="10" fill="currentColor" opacity=".16" transform="rotate(-9 140 90)" />
          <rect x="78" y="18" width="128" height="170" rx="10" fill="currentColor" />
          {[0, 1, 2, 3, 4, 5, 6].map(i => <rect key={i} x="94" y={38 + i * 18} width={i % 3 === 1 ? 96 : 70} height="7" rx="3.500" fill="#fff" opacity={i === 3 ? 1 : 0.45} />)}
          <rect x="172" y="90" width="22" height="11" rx="3" fill="#ff5a5f" />
        </g>
      )}
      {art === "stack" && (
        <g stroke="#fff" strokeWidth="2">
          {[3, 2, 1, 0].map(i => <path key={i} d={`M140 ${34 + i * 26}l92 34-92 34-92-34z`} fill="currentColor" opacity={1 - i * 0.22} />)}
        </g>
      )}
      {art === "cells" && (
        <g>
          {[[70, 62, 38], [158, 108, 46], [212, 48, 30], [96, 138, 24], [246, 128, 20], [24, 124, 18]].map(([x, y, r], i) => (
            <g key={i}><circle cx={x} cy={y} r={r} fill="currentColor" opacity={1 - i * 0.1} /><ellipse cx={x} cy={y} rx={r * 0.5} ry={r * 0.36} fill="#000" opacity=".2" transform={`rotate(${i * 31} ${x} ${y})`} /></g>
          ))}
        </g>
      )}
      {art === "cursors" && (
        <g>
          <rect x="34" y="42" width="116" height="52" rx="8" fill="currentColor" opacity=".2" />
          <rect x="122" y="92" width="118" height="46" rx="8" fill="currentColor" opacity=".38" />
          <rect x="34" y="42" width="116" height="52" fill="none" stroke="currentColor" strokeWidth="2" />
          {[[34, 42], [150, 42], [34, 94], [150, 94]].map(([x, y]) => <rect key={`${x}-${y}`} x={x - 4} y={y - 4} width="8" height="8" fill="#fff" stroke="currentColor" strokeWidth="2" />)}
          {[[150, 94, "#ff5a5f"], [222, 44, "currentColor"], [70, 116, "#f2c14e"]].map(([x, y, c], i) => <path key={i} d={`M${x} ${y}l26 16-12 2-5 11z`} fill={c as string} />)}
        </g>
      )}
    </svg>
  );
}
