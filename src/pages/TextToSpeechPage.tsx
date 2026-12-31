import { TextToVoice } from "@/components/TextToVoice";
import { VoiceToText } from "@/components/VoiceToText";
import { MessageSquare, Sparkles } from "lucide-react";

interface TextToSpeechPageProps {
  language: string;
  initialText?: string;
}

export function TextToSpeechPage({ language, initialText = "" }: TextToSpeechPageProps) {
  return (
    <div className="space-y-6 animate-fade-in">
      <div className="lavender-panel p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-primary">
            <Sparkles className="h-3.5 w-3.5" />
            Web Speech Synthesis &amp; Two-Way Support
          </div>
          <h2 className="text-2xl font-bold text-foreground">Text to Speech Studio</h2>
          <p className="text-sm text-muted-foreground max-w-2xl">
            Convert recognized sign language text into spoken output in English (India),
            Tamil, or Hindi. Voice-to-Text for hearing users is also preserved below for
            two-way communication.
          </p>
        </div>
      </div>

      <TextToVoice language={language} initialText={initialText} />

      <div className="space-y-3 pt-2">
        <div className="flex items-center gap-2 text-sm font-semibold text-muted-foreground">
          <MessageSquare className="h-4 w-4 text-primary" />
          Preserved Companion Feature: Voice to Text (For Hearing Users)
        </div>
        <VoiceToText language={language} />
      </div>
    </div>
  );
}
