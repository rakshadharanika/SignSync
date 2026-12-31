import { useState } from "react";
import { Volume2, VolumeX } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

interface TextToSpeechButtonProps {
  text: string;
  language: string;
  className?: string;
}

const BCP47_MAP: Record<string, string> = {
  en: "en-IN",
  ta: "ta-IN",
  hi: "hi-IN",
};

export function TextToSpeechButton({
  text,
  language,
  className,
}: TextToSpeechButtonProps) {
  const [isSpeaking, setIsSpeaking] = useState(false);

  const speak = () => {
    if (!text || isSpeaking || !("speechSynthesis" in window)) return;

    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = BCP47_MAP[language] || language || "en-IN";
    utterance.rate = 0.92;
    utterance.pitch = 1;

    utterance.onstart = () => setIsSpeaking(true);
    utterance.onend = () => setIsSpeaking(false);
    utterance.onerror = () => setIsSpeaking(false);

    window.speechSynthesis.speak(utterance);
  };

  const stop = () => {
    window.speechSynthesis.cancel();
    setIsSpeaking(false);
  };

  if (!text) return null;

  return (
    <Button
      variant="outline"
      size="sm"
      onClick={isSpeaking ? stop : speak}
      className={cn("gap-2 border-primary/30 hover:bg-primary/10", className)}
      aria-label={isSpeaking ? "Stop speaking" : "Speak text aloud"}
    >
      {isSpeaking ? (
        <>
          <VolumeX className="h-4 w-4 text-primary" />
          Stop
        </>
      ) : (
        <>
          <Volume2 className="h-4 w-4 text-primary" />
          Speak
        </>
      )}
    </Button>
  );
}
