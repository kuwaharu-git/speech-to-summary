from typing import Optional, TypedDict

import whisper
from langchain_community.llms import Ollama
from langgraph.graph import StateGraph


class GraphState(TypedDict):
    audio_path: str
    transcript: Optional[str]
    summary: Optional[str]


llm = Ollama(
    model="llama3.2:3b",
    temperature=0.2,
)


# Whisper文字起こしノード
def whisper_transcription_node(state: GraphState) -> GraphState:
    # Whisperモデルをロードする
    model = whisper.load_model("small")

    audio = whisper.load_audio(state["audio_path"])
    sample_rate = getattr(whisper.audio, "SAMPLE_RATE", 16000)
    chunk_size = 30 * sample_rate

    options = whisper.DecodingOptions()
    transcripts = []
    for chunk_idx, start in enumerate(
        range(0, len(audio), chunk_size), start=1
    ):
        chunk = audio[start : start + chunk_size]
        chunk = whisper.pad_or_trim(chunk)
        mel = whisper.log_mel_spectrogram(chunk, n_mels=model.dims.n_mels).to(
            model.device
        )
        _, probs = model.detect_language(mel)
        print(
            f"Detected language (chunk {chunk_idx}): {max(probs, key=probs.get)}"
        )
        result = whisper.decode(model, mel, options)
        transcripts.append(result.text.strip())

    # 文字起こし結果を状態に保存する
    return {**state, "transcript": "\n".join(filter(None, transcripts))}


def summarize_node(state: GraphState) -> GraphState:
    prompt = f"""
        以下は音声の文字起こしです。
        内容を日本語で簡潔に要約してください。
        誤字脱字があれば修正してください。
        ---
        {state["transcript"]}
        ---
    """
    summary = llm.invoke(prompt)

    return {**state, "summary": summary}


if __name__ == "__main__":
    # グラフの構築
    graph = StateGraph(GraphState)
    graph.add_node("transcribe", whisper_transcription_node)
    graph.add_node("summarize", summarize_node)
    graph.set_entry_point("transcribe")
    graph.add_edge("transcribe", "summarize")
    graph.set_finish_point("summarize")

    app = graph.compile()

    # ファイルパスを指定して実行
    audio_path = input("Enter the path to the audio file: ").strip()

    result = app.invoke(
        {
            "audio_path": audio_path,
            "transcript": None,
            "summary": None,
        }
    )

    print("=== Transcript ===")
    print(result["transcript"])

    print("\n=== Summary ===")
    print(result["summary"])
