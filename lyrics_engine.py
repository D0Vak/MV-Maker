import whisper
import os

class LyricsEngine:
    def __init__(self, model_size="base"):
        print(f"Loading Whisper model ({model_size})...")
        # Note: This requires ffmpeg to be installed on the system
        self.model = whisper.load_model(model_size)

    def extract_lyrics(self, audio_path, text_file=None):
        print(f"Transcribing audio: {audio_path}")
        result = self.model.transcribe(audio_path, verbose=False, fp16=False)
        
        raw_segments = result['segments']
        
        if text_file and os.path.exists(text_file):
            print(f"Aligning with external lyrics file: {text_file}")
            with open(text_file, 'r', encoding='utf-8') as f:
                external_lines = [line.strip() for line in f.readlines() if line.strip()]
            
            # Map external lines to Whisper timestamps
            aligned_segments = []
            for i, line in enumerate(external_lines):
                if i < len(raw_segments):
                    aligned_segments.append({
                        "start": raw_segments[i]['start'],
                        "end": raw_segments[i]['end'],
                        "text": line
                    })
            return aligned_segments
        
        segments = []
        for segment in raw_segments:
            segments.append({
                "start": segment['start'],
                "end": segment['end'],
                "text": segment['text'].strip()
            })
        return segments

    @staticmethod
    def get_current_lyric(segments, t):
        for segment in segments:
            if segment['start'] <= t <= segment['end']:
                return segment['text']
        return ""
