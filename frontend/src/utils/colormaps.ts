export type ColorPalette = 'anomaly' | 'temperature' | 'uncertainty' | 'mhw_prob' | 'depth'

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

function sampleStops(tRaw: number, stops: [number, number, number, number][]): [number, number, number] {
  const t = Math.max(0, Math.min(1, tRaw))
  for (let i = 0; i < stops.length - 1; i++) {
    const [p0, r0, g0, b0] = stops[i]
    const [p1, r1, g1, b1] = stops[i + 1]
    if (t >= p0 && t <= p1) {
      const f = (t - p0) / Math.max(p1 - p0, 1e-6)
      return [Math.round(lerp(r0, r1, f)), Math.round(lerp(g0, g1, f)), Math.round(lerp(b0, b1, f))]
    }
  }
  const last = stops[stops.length - 1]
  return [last[1], last[2], last[3]]
}

const ANOMALY_STOPS: [number, number, number, number][] = [
  [0.0, 12, 54, 138],
  [0.25, 45, 134, 219],
  [0.45, 178, 224, 245],
  [0.5, 241, 246, 250],
  [0.58, 254, 217, 142],
  [0.75, 245, 124, 52],
  [0.9, 214, 39, 40],
  [1.0, 127, 0, 29],
]

const TEMP_STOPS: [number, number, number, number][] = [
  [0.0, 8, 24, 68],
  [0.2, 16, 78, 139],
  [0.42, 22, 152, 178],
  [0.62, 118, 207, 148],
  [0.78, 245, 196, 66],
  [0.9, 235, 92, 42],
  [1.0, 145, 12, 34],
]

const UNCERTAINTY_STOPS: [number, number, number, number][] = [
  [0.0, 14, 24, 54],
  [0.25, 65, 36, 122],
  [0.5, 156, 48, 128],
  [0.75, 232, 108, 76],
  [1.0, 253, 231, 125],
]

const MHW_PROB_STOPS: [number, number, number, number][] = [
  [0.0, 10, 25, 47],
  [0.25, 23, 62, 102],
  [0.5, 217, 119, 6],
  [0.75, 225, 29, 72],
  [1.0, 255, 205, 86],
]

const DEPTH_STOPS: [number, number, number, number][] = [
  [0.0, 12, 26, 48],
  [0.25, 14, 116, 144],
  [0.55, 245, 158, 11],
  [0.8, 239, 68, 68],
  [1.0, 190, 18, 60],
]

export function valueToRgb(value: number, palette: ColorPalette, vmin: number, vmax: number): [number, number, number] {
  const t = (value - vmin) / Math.max(vmax - vmin, 1e-6)
  switch (palette) {
    case 'anomaly':
      return sampleStops(t, ANOMALY_STOPS)
    case 'temperature':
      return sampleStops(t, TEMP_STOPS)
    case 'uncertainty':
      return sampleStops(t, UNCERTAINTY_STOPS)
    case 'mhw_prob':
      return sampleStops(t, MHW_PROB_STOPS)
    case 'depth':
      return sampleStops(t, DEPTH_STOPS)
  }
}

export function rgbString(rgb: [number, number, number], alpha = 1): string {
  return alpha >= 1 ? `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})` : `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`
}

export function cssGradient(palette: ColorPalette): string {
  const stops = Array.from({ length: 9 }, (_, i) => {
    const f = i / 8
    const rgb = valueToRgb(f, palette, 0, 1)
    return `${rgbString(rgb)} ${(f * 100).toFixed(0)}%`
  })
  return `linear-gradient(90deg, ${stops.join(', ')})`
}
