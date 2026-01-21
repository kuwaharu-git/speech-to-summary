import tempfile
from pathlib import Path
from typing import Optional, TypedDict

import streamlit as st
import whisper
from langchain_community.llms import Ollama
from langgraph.graph import StateGraph


class GraphState(TypedDict):
    audio_path: str
    transcript: Optional[str]
    summary: Optional[str]


@st.cache_resource
def load_llm():
    return Ollama(
        model="llama3.2:3b",
        temperature=0.2,
    )


def whisper_transcription_node(state: GraphState) -> GraphState:
    model = whisper.load_model("small")

    audio = whisper.load_audio(state["audio_path"])
    sample_rate = getattr(whisper.audio, "SAMPLE_RATE", 16000)
    chunk_size = 30 * sample_rate

    options = whisper.DecodingOptions()
    transcripts = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    total_chunks = (len(audio) + chunk_size - 1) // chunk_size

    for chunk_idx, start in enumerate(
        range(0, len(audio), chunk_size), start=1
    ):
        chunk = audio[start : start + chunk_size]
        chunk = whisper.pad_or_trim(chunk)
        mel = whisper.log_mel_spectrogram(chunk, n_mels=model.dims.n_mels).to(
            model.device
        )
        _, probs = model.detect_language(mel)
        detected_lang = max(probs, key=probs.get)

        status_text.text(
            f"文字起こし中... チャンク {chunk_idx}/{total_chunks} (言語: {detected_lang})"
        )
        progress_bar.progress(chunk_idx / total_chunks)

        result = whisper.decode(model, mel, options)
        transcripts.append(result.text.strip())

    progress_bar.empty()
    status_text.empty()

    return {**state, "transcript": "\n".join(filter(None, transcripts))}


def summarize_node(state: GraphState) -> GraphState:
    llm = load_llm()

    with st.spinner("要約を生成中..."):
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


def create_pipeline():
    graph = StateGraph(GraphState)
    graph.add_node("transcribe", whisper_transcription_node)
    graph.add_node("summarize", summarize_node)
    graph.set_entry_point("transcribe")
    graph.add_edge("transcribe", "summarize")
    graph.set_finish_point("summarize")
    return graph.compile()


def main():
    st.set_page_config(
        page_title="音声文字起こし & 要約",
        page_icon="🎤",
        layout="wide",
    )

    st.title("🎤 音声文字起こし & 要約アプリ")
    st.markdown(
        "音声ファイルをアップロードして、文字起こしと要約を生成します。"
    )

    uploaded_file = st.file_uploader(
        "音声ファイルを選択してください",
        type=["mp3", "wav", "m4a", "ogg", "flac"],
        help="対応フォーマット: MP3, WAV, M4A, OGG, FLAC",
    )

    if uploaded_file is not None:
        st.audio(
            uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}"
        )

        if st.button("文字起こし & 要約を実行", type="primary"):
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(uploaded_file.name).suffix
            ) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                app = create_pipeline()

                result = app.invoke(
                    {
                        "audio_path": tmp_path,
                        "transcript": None,
                        "summary": None,
                    }
                )

                st.success("処理が完了しました！")

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("📝 文字起こし")
                    st.text_area(
                        "文字起こし結果",
                        result["transcript"],
                        height=400,
                        label_visibility="collapsed",
                    )

                with col2:
                    st.subheader("📋 要約")
                    st.text_area(
                        "要約結果",
                        result["summary"],
                        height=400,
                        label_visibility="collapsed",
                    )

            except Exception as e:
                st.error(f"エラーが発生しました: {str(e)}")
            finally:
                Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
