import gradio as gr
import config
from stt import transcribe
from intent import classify
from tools import execute_intent
from problems import log_problem


def _check_api_key() -> str | None:
    """Return an error message if GROQ_API_KEY is missing, else None."""
    if not config.GROQ_API_KEY:
        return "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
    return None


def run_pipeline(audio_path: str | None) -> tuple[str, str, str, str]:
    if not audio_path:
        return "No audio provided.", "", "", ""

    # STT
    try:
        transcription = transcribe(audio_path)
    except Exception as e:
        key_err = _check_api_key()
        if key_err:
            return key_err, "", "", ""
        log_problem("STT", e)
        return "Transcription failed. See problems.txt for details.", "", "", str(e)

    # Intent classification
    try:
        intents = classify(transcription)
    except Exception as e:
        log_problem("Intent Classification", e)
        return transcription, "Intent classification failed.", "", str(e)

    # Tool execution
    results = []
    for intent_obj in intents:
        try:
            result = execute_intent(intent_obj)
        except Exception as e:
            log_problem("Tool Execution", e)
            result = f"Error executing {intent_obj.get('intent', 'unknown')}: {e}"
        results.append(result)

    intents_str = "\n".join(i.get("intent", "unknown") for i in intents)
    actions_str = "\n".join(
        f"{i.get('intent')}: {list(i.get('parameters', {}).values())}"
        for i in intents
    )
    output_str = "\n\n---\n\n".join(results)

    return transcription, intents_str, actions_str, output_str


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Voice-Controlled Local AI Agent") as demo:
        gr.Markdown("# Voice-Controlled Local AI Agent")
        gr.Markdown("Speak a command or upload an audio file. Supports compound commands.")

        audio_input = gr.Audio(
            sources=["microphone", "upload"],
            type="filepath",
            label="Audio Input",
        )
        submit_btn = gr.Button("Process", variant="primary")

        with gr.Column():
            transcription_box = gr.Textbox(label="Transcription", interactive=False)
            intents_box = gr.Textbox(label="Detected Intents", interactive=False)
            actions_box = gr.Textbox(label="Actions Taken", interactive=False)
            output_box = gr.Textbox(label="Final Output", lines=10, interactive=False)

        submit_btn.click(
            fn=run_pipeline,
            inputs=[audio_input],
            outputs=[transcription_box, intents_box, actions_box, output_box],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
