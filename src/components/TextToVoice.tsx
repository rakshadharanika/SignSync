import { useState, useCallback, useRef, useEffect } from "react";
import { Volume2, Play, Square, RotateCcw, Trash2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Slider } from "@/components/ui/slider";
import { StatusIndicator } from "@/components/StatusIndicator";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { cn } from "@/lib/utils";

interface TextToVoiceProps {
  language: string;
  initialText?: string;
}

const LANGUAGE_MAP: Record<string, string> = {
  en: "en-IN",
  ta: "ta-IN",
  hi: "hi-IN",
};

export function TextToVoice({ language, initialText = "" }: TextToVoiceProps) {
  const [text, setText] = useState(initialText);
  const [lastSpoken, setLastSpoken] = useState("");
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rate, setRate] = useState(0.95);
  const [pitch, setPitch] = useState(1.0);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedVoiceURI, setSelectedVoiceURI] = useState<string>("auto");
  const utteranceRef = useRef<SpeechSynthesisUtterance | null>(null);

  useEffect(() => {
    if (initialText) setText(initialText);
  }, [initialText]);

  useEffect(() => {
    if (!("speechSynthesis" in window)) return;
    const loadVoices = () => {
      const list = window.speechSynthesis.getVoices();
      setVoices(list);
    };
    loadVoices();
    window.speechSynthesis.onvoiceschanged = loadVoices;
    return () => {
      window.speechSynthesis.onvoiceschanged = null;
    };
  }, []);

  const speakValue = useCallback(
    (content: string) => {
      const cleaned = content.trim();
      if (!cleaned) {
        setError("Please enter some text to speak.");
        return;
      }

      if (!("speechSynthesis" in window)) {
        setError("Text-to-speech is not supported in your browser. Try Chrome or Edge.");
        return;
      }

      setError(null);
      window.speechSynthesis.cancel();

      const utterance = new SpeechSynthesisUtterance(cleaned);
      const targetLang = LANGUAGE_MAP[language] || "en-IN";
      utterance.lang = targetLang;
      utterance.rate = rate;
      utterance.pitch = pitch;

      if (selectedVoiceURI !== "auto") {
        const match = voices.find((v) => v.voiceURI === selectedVoiceURI);
        if (match) utterance.voice = match;
      } else {
        const localeMatch =
          voices.find((v) => v.lang.toLowerCase() === targetLang.toLowerCase()) ||
          voices.find((v) => v.lang.toLowerCase().startsWith(language.toLowerCase()));
        if (localeMatch) utterance.voice = localeMatch;
      }

      utterance.onstart = () => {
        setIsSpeaking(true);
        setLastSpoken(cleaned);
      };
      utterance.onend = () => setIsSpeaking(false);
      utterance.onerror = () => {
        setError("Failed to speak text. Please check browser audio permissions.");
        setIsSpeaking(false);
      };

      utteranceRef.current = utterance;
      window.speechSynthesis.speak(utterance);
    },
    [language, pitch, rate, selectedVoiceURI, voices]
  );

  const stopSpeaking = useCallback(() => {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
  }, []);

  const repeatLast = () => {
    if (lastSpoken) speakValue(lastSpoken);
    else if (text.trim()) speakValue(text);
  };

  return (
    <article className="feature-card" aria-labelledby="text-to-voice-heading">
      <div className="flex items-start justify-between mb-5">
        <div className="flex items-center gap-3">
          <div className="p-3 rounded-xl bg-primary/10">
            <Volume2 className="h-6 w-6 text-primary" aria-hidden="true" />
          </div>
          <div>
            <h2 id="text-to-voice-heading" className="text-xl font-semibold text-foreground">
              Text to Speech
            </h2>
            <p className="text-sm text-muted-foreground">
              Convert recognized sign text or typed messages into voice
            </p>
          </div>
        </div>
        <StatusIndicator
          status={isSpeaking ? "active" : error ? "error" : "idle"}
          label={isSpeaking ? "Speaking..." : error ? "Error" : "Ready"}
        />
      </div>

      <div className="space-y-5">
        <div>
          <label htmlFor="text-input" className="sr-only">
            Enter text to speak
          </label>
          <Textarea
            id="text-input"
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              setError(null);
            }}
            placeholder="Type your message or bring in detected sign text..."
            className="min-h-[130px] text-lg rounded-xl border-2 border-border bg-secondary/40 p-4 resize-none focus:border-primary transition-colors"
            disabled={isSpeaking}
          />
          {error && (
            <p className="mt-2 text-sm text-destructive" role="alert">
              {error}
            </p>
          )}
        </div>

        {/* Speech controls */}
        <div className="grid sm:grid-cols-3 gap-4 p-4 rounded-xl bg-secondary/60 border border-border/70">
          <div className="space-y-2">
            <div className="flex justify-between text-xs font-medium text-muted-foreground">
              <span>Speed (Rate)</span>
              <span className="text-foreground">{rate.toFixed(2)}x</span>
            </div>
            <Slider
              value={[rate]}
              min={0.5}
              max={1.6}
              step={0.05}
              onValueChange={([v]) => setRate(v)}
            />
          </div>

          <div className="space-y-2">
            <div className="flex justify-between text-xs font-medium text-muted-foreground">
              <span>Pitch</span>
              <span className="text-foreground">{pitch.toFixed(2)}</span>
            </div>
            <Slider
              value={[pitch]}
              min={0.6}
              max={1.5}
              step={0.05}
              onValueChange={([v]) => setPitch(v)}
            />
          </div>

          <div className="space-y-1.5">
            <span className="text-xs font-medium text-muted-foreground block">Voice</span>
            <Select value={selectedVoiceURI} onValueChange={setSelectedVoiceURI}>
              <SelectTrigger className="h-9 bg-background rounded-lg text-xs">
                <SelectValue placeholder="Auto voice" />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="auto">Auto ({LANGUAGE_MAP[language] || "en-IN"})</SelectItem>
                {voices.slice(0, 30).map((voice) => (
                  <SelectItem key={voice.voiceURI} value={voice.voiceURI} className="text-xs">
                    {voice.name} ({voice.lang})
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        </div>

        {/* Action buttons */}
        <div className="flex flex-wrap gap-3 justify-center">
          <Button
            variant={isSpeaking ? "destructive" : "default"}
            size="lg"
            onClick={isSpeaking ? stopSpeaking : () => speakValue(text)}
            disabled={!text.trim() && !isSpeaking}
            className={cn("min-w-[155px] gap-2", isSpeaking && "animate-pulse-soft")}
          >
            {isSpeaking ? (
              <>
                <Square className="h-4 w-4" />
                Stop
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Speak Text
              </>
            )}
          </Button>

          <Button
            variant="outline"
            size="lg"
            onClick={repeatLast}
            disabled={isSpeaking || (!lastSpoken && !text.trim())}
            className="gap-2 border-primary/30 hover:bg-primary/10"
          >
            <RotateCcw className="h-4 w-4" />
            Repeat
          </Button>

          <Button
            variant="ghost"
            size="lg"
            onClick={() => {
              stopSpeaking();
              setText("");
              setError(null);
            }}
            disabled={!text && !isSpeaking}
            className="gap-2 text-muted-foreground hover:text-destructive"
          >
            <Trash2 className="h-4 w-4" />
            Clear
          </Button>
        </div>
      </div>
    </article>
  );
}
