import { forwardRef, useImperativeHandle, useRef } from 'react';

// Soundboard and neck anchors in the 1672 × 941 hero photograph.
const strings = [
  [1006, 577, 1440, 414], [1015, 585, 1438, 422], [1025, 591, 1435, 431],
  [1035, 598, 1431, 440], [1048, 602, 1428, 448], [1060, 606, 1423, 457],
  [1074, 610, 1419, 465], [1091, 612, 1414, 474], [1106, 614, 1409, 482],
  [1124, 616, 1405, 491], [1144, 616, 1399, 500], [1163, 616, 1395, 509],
  [1185, 616, 1389, 517], [1205, 614, 1384, 525], [1227, 612, 1379, 533],
  [1253, 607, 1372, 543],
];

export interface HarpHandle { pluck: (stringId: number) => void }

const HarpArtwork = forwardRef<HarpHandle>(function HarpArtwork(_, ref) {
  const paths = useRef<(SVGPathElement | null)[]>([]);

  function excite(index: number, delay = 0) {
    const path = paths.current[index];
    if (!path?.animate || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const [x, y, endX, endY] = strings[index];
    const length = Math.hypot(endY - y, endX - x);
    // Endpoints stay fixed. The centre oscillates perpendicular to the string.
    const frames = Array.from({ length: 29 }, (_, i) => {
      const t = i / 28;
      const bend = 10 * Math.exp(-4.8 * t) * Math.sin(12 * Math.PI * t);
      const cx = (x + endX) / 2 - (endY - y) / length * bend;
      const cy = (y + endY) / 2 + (endX - x) / length * bend;
      return { d: `path("M ${x} ${y} Q ${cx} ${cy} ${endX} ${endY}")`, opacity: (1 - t) ** 1.6 };
    });
    path.getAnimations().forEach(animation => animation.cancel());
    path.animate(frames, { duration: 880, delay });
  }

  useImperativeHandle(ref, () => ({ pluck: stringId => excite(stringId - 1) }), []);

  return (
    <div className="hero-image">
      <div className="hero-instrument" data-loupe="main">
        <img
          src="/saung-hero.webp"
          draggable={false}
          alt="A red, black, and gold saung-gauk on its stand overlooking the temples of Bagan."
          width="1672"
          height="941"
          onLoad={() => strings.forEach((_, i) => excite(i, 500 + i * 42))}
        />
        <svg className="hero-strings" viewBox="0 0 1672 941" aria-hidden="true" fill="none">
          <defs>
            <linearGradient id="string-light">
              <stop stopColor="#ffd885" />
              <stop offset=".46" stopColor="#fffde5" />
              <stop offset="1" stopColor="#f1b245" />
            </linearGradient>
          </defs>
          {strings.map(([x, y, endX, endY], i) => (
            <g key={x}>
              <path
                ref={node => { paths.current[i] = node; }}
                d={`M${x} ${y} L${endX} ${endY}`}
                stroke="url(#string-light)"
                strokeWidth="2.8"
                opacity="0"
              />
              <line
                x1={x} y1={y} x2={endX} y2={endY}
                stroke="transparent"
                strokeWidth="12"
                pointerEvents="stroke"
                onPointerEnter={() => excite(i)}
              />
            </g>
          ))}
        </svg>
      </div>
    </div>
  );
});

export default HarpArtwork;
