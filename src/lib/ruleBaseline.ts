/**
 * Preserved Rule-Based Heuristic Baseline Classifier (NON-ML).
 *
 * IMPORTANT: This is NOT a trained machine learning model (not SVM, MLP, or CNN).
 * It uses simple finger-extension rules on a single hand as a fallback baseline
 * when no trained ML model is available.
 *
 * Cleaned up from the original SignDetection.tsx so rules do not silently shadow
 * each other. Reported confidence is fixed heuristic certainty — NOT calibrated
 * model probability.
 */

export interface BaselinePrediction {
  label: string;
  confidence: number;
  note: string;
}

export const BASELINE_SUPPORTED_SIGNS = [
  "Hello",
  "YES",
  "NO",
  "OK",
  "I LOVE YOU",
  "1",
  "2",
  "3",
  "4",
  "L",
  "Y",
];

export function classifyRuleBaseline(
  landmarks: number[][]
): BaselinePrediction | null {
  if (!landmarks || landmarks.length < 21) return null;

  const wrist = landmarks[0];
  const thumbTip = landmarks[4];
  const thumbMcp = landmarks[2];
  const indexTip = landmarks[8];
  const indexPip = landmarks[6];
  const middleTip = landmarks[12];
  const middlePip = landmarks[10];
  const ringTip = landmarks[16];
  const ringPip = landmarks[14];
  const pinkyTip = landmarks[20];
  const pinkyPip = landmarks[18];

  // Handedness-agnostic thumb extension via distance to wrist vs MCP
  const dist2D = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const palmSize = Math.max(dist2D(wrist, landmarks[9]), 1e-4);
  const thumbExtended =
    dist2D(thumbTip, landmarks[17]) > dist2D(thumbMcp, landmarks[17]) * 1.15 &&
    dist2D(thumbTip, indexPip) > palmSize * 0.45;

  const indexExtended = indexTip[1] < indexPip[1];
  const middleExtended = middleTip[1] < middlePip[1];
  const ringExtended = ringTip[1] < ringPip[1];
  const pinkyExtended = pinkyTip[1] < pinkyPip[1];

  const extendedCount =
    Number(indexExtended) +
    Number(middleExtended) +
    Number(ringExtended) +
    Number(pinkyExtended);

  const thumbIndexTouch = dist2D(thumbTip, indexTip) < palmSize * 0.35;

  const note = "Rule-based heuristic baseline (non-ML)";

  // 1. OK (thumb & index touching, remaining three extended)
  if (thumbIndexTouch && middleExtended && ringExtended && pinkyExtended) {
    return { label: "OK", confidence: 0.85, note };
  }

  // 2. Open Palm -> Hello
  if (thumbExtended && extendedCount === 4) {
    return { label: "Hello", confidence: 0.85, note };
  }

  // 3. Four fingers without thumb -> 4
  if (!thumbExtended && extendedCount === 4) {
    return { label: "4", confidence: 0.85, note };
  }

  // 4. Three fingers (index, middle, ring) -> 3
  if (indexExtended && middleExtended && ringExtended && !pinkyExtended) {
    return { label: "3", confidence: 0.85, note };
  }

  // 5. I Love You (thumb + index + pinky)
  if (thumbExtended && indexExtended && pinkyExtended && !middleExtended && !ringExtended) {
    return { label: "I LOVE YOU", confidence: 0.9, note };
  }

  // 6. L shape (thumb + index)
  if (thumbExtended && indexExtended && !middleExtended && !ringExtended && !pinkyExtended) {
    return { label: "L", confidence: 0.8, note };
  }

  // 7. Y shape (thumb + pinky)
  if (thumbExtended && pinkyExtended && !indexExtended && !middleExtended && !ringExtended) {
    return { label: "Y", confidence: 0.8, note };
  }

  // 8. Two fingers (index + middle) -> 2
  if (indexExtended && middleExtended && !ringExtended && !pinkyExtended) {
    return { label: "2", confidence: 0.85, note };
  }

  // 9. One finger (index) -> 1
  if (indexExtended && !middleExtended && !ringExtended && !pinkyExtended) {
    return { label: "1", confidence: 0.85, note };
  }

  // 10. Thumbs up -> YES
  if (thumbExtended && extendedCount === 0) {
    return { label: "YES", confidence: 0.85, note };
  }

  // 11. Closed fist -> NO
  if (!thumbExtended && extendedCount === 0) {
    return { label: "NO", confidence: 0.8, note };
  }

  return null;
}
