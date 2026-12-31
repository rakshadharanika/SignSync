/**
 * Hand-landmark normalization matching `backend/ml/preprocessing_utils.py`.
 *
 * Geometry:
 * - Up to 2 hands, 21 landmarks each, 3 coords (x, y, z).
 * - Wrist-relative translation + max Euclidean distance scaling per hand.
 * - Slot layout: Left hand [0..62], Right hand [63..125] -> 126 floats/frame.
 */

export const NUM_HANDS = 2;
export const NUM_LANDMARKS = 21;
export const FEATURES_PER_HAND = NUM_LANDMARKS * 3; // 63
export const FEATURES_PER_FRAME = NUM_HANDS * FEATURES_PER_HAND; // 126
export const DEFAULT_SEQUENCE_LENGTH = 20;

export interface NormalizedLandmark {
  x: number;
  y: number;
  z?: number;
}

export function normalizeSingleHand(landmarks: NormalizedLandmark[]): number[] {
  if (!landmarks || landmarks.length !== NUM_LANDMARKS) {
    return new Array(FEATURES_PER_HAND).fill(0);
  }

  const wx = landmarks[0].x;
  const wy = landmarks[0].y;
  const wz = landmarks[0].z ?? 0;

  const rel: Array<[number, number, number]> = landmarks.map((lm) => [
    lm.x - wx,
    lm.y - wy,
    (lm.z ?? 0) - wz,
  ]);

  let maxDist = 0;
  for (const [dx, dy, dz] of rel) {
    const d = Math.hypot(dx, dy, dz);
    if (d > maxDist) maxDist = d;
  }
  const scale = maxDist < 1e-6 || !Number.isFinite(maxDist) ? 1.0 : maxDist;

  const out: number[] = [];
  for (const [dx, dy, dz] of rel) {
    out.push(dx / scale, dy / scale, dz / scale);
  }
  return out;
}

export function packHandsFeatureVector(
  hands: NormalizedLandmark[][],
  handedness?: string[]
): number[] {
  const vector = new Array<number>(FEATURES_PER_FRAME).fill(0);
  if (!hands || hands.length === 0) return vector;

  type Pair = { label: string; lm: NormalizedLandmark[] };
  let pairs: Pair[] = [];

  if (handedness && handedness.length === hands.length) {
    pairs = hands.map((lm, i) => ({
      label: String(handedness[i] || "").trim().toLowerCase(),
      lm,
    }));
  } else {
    const sorted = [...hands].sort((a, b) => (a[0]?.x ?? 0) - (b[0]?.x ?? 0));
    pairs = sorted.slice(0, NUM_HANDS).map((lm, i) => ({
      label: i === 0 ? "left" : "right",
      lm,
    }));
  }

  let leftFilled = false;
  let rightFilled = false;

  for (const { label, lm } of pairs) {
    if (!lm || lm.length !== NUM_LANDMARKS) continue;
    const norm = normalizeSingleHand(lm);

    if (label.includes("left") && !leftFilled) {
      for (let i = 0; i < FEATURES_PER_HAND; i++) vector[i] = norm[i];
      leftFilled = true;
    } else if (label.includes("right") && !rightFilled) {
      for (let i = 0; i < FEATURES_PER_HAND; i++) {
        vector[FEATURES_PER_HAND + i] = norm[i];
      }
      rightFilled = true;
    } else if (!leftFilled) {
      for (let i = 0; i < FEATURES_PER_HAND; i++) vector[i] = norm[i];
      leftFilled = true;
    } else if (!rightFilled) {
      for (let i = 0; i < FEATURES_PER_HAND; i++) {
        vector[FEATURES_PER_HAND + i] = norm[i];
      }
      rightFilled = true;
    }
  }

  return vector;
}

export class SequenceBuffer {
  private frames: number[][] = [];
  private readonly maxLen: number;

  constructor(maxLen = DEFAULT_SEQUENCE_LENGTH) {
    this.maxLen = maxLen;
  }

  push(frameVector: number[]): void {
    this.frames.push(frameVector);
    if (this.frames.length > this.maxLen) {
      this.frames.shift();
    }
  }

  clear(): void {
    this.frames = [];
  }

  get length(): number {
    return this.frames.length;
  }

  isFull(): boolean {
    return this.frames.length >= this.maxLen;
  }

  getSequence(): number[][] {
    return this.frames.slice();
  }
}

export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

export function drawHandOverlay(
  ctx: CanvasRenderingContext2D,
  landmarks: NormalizedLandmark[],
  width: number,
  height: number,
  handIndex = 0
): void {
  const strokeColor = handIndex === 0 ? "#7C3AED" : "#A855F7";
  const jointColor = handIndex === 0 ? "#FFFFFF" : "#F3E8FF";

  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 3;
  for (const [start, end] of HAND_CONNECTIONS) {
    const p1 = landmarks[start];
    const p2 = landmarks[end];
    if (!p1 || !p2) continue;
    ctx.beginPath();
    ctx.moveTo(p1.x * width, p1.y * height);
    ctx.lineTo(p2.x * width, p2.y * height);
    ctx.stroke();
  }

  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * width, lm.y * height, 4.5, 0, 2 * Math.PI);
    ctx.fillStyle = jointColor;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = strokeColor;
    ctx.stroke();
  }
}
