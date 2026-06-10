import os
import io
import re
import asyncio
import logging
import subprocess
import threading
from datetime import datetime
from flask import Flask, request, abort
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from google import genai
from google.genai import types

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = "".join(c for c in os.environ["TELEGRAM_BOT_TOKEN"] if c.isascii() and c.isprintable())
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()
WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "").rstrip("/")
PORT = int(os.environ.get("PORT", 5000))

client = genai.Client(api_key=GEMINI_API_KEY)

user_histories: dict[int, list[dict]] = {}

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_RETRIES = 4
RETRY_DELAYS = [1, 2, 4, 8]

SUPPORTED_PDF_MIME = {"application/pdf"}
SUPPORTED_TEXT_EXTENSIONS = {
    ".txt", ".csv", ".md", ".json", ".xml", ".yaml", ".yml",
    ".log", ".py", ".js", ".ts", ".html", ".css",
}

SYSTEM_PROMPT = (
    "You are a helpful, friendly, and concise AI assistant in a Telegram chat. "
    "Keep responses clear and well-formatted for messaging apps. "
    "Use plain text — avoid heavy markdown that doesn't render well in Telegram."
)

flask_app = Flask(__name__)
bot_application: Application | None = None
bot_loop: asyncio.AbstractEventLoop | None = None


@flask_app.route("/", methods=["GET"])
@flask_app.route("/health", methods=["GET"])
def health():
    return {"status": "running", "mode": "webhook"}, 200


@flask_app.route("/webhook", methods=["POST"])
def webhook():
    if not bot_application or not bot_loop:
        abort(503)
    data = request.get_json(force=True)
    update = Update.de_json(data, bot_application.bot)
    asyncio.run_coroutine_threadsafe(
        bot_application.process_update(update), bot_loop
    )
    return "OK", 200


async def _gemini_with_retry(contents, config) -> str:
    last_error = None
    for attempt, delay in enumerate(RETRY_DELAYS[:MAX_RETRIES]):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=contents,
                config=config,
            )
            return response.text or "Sorry, I couldn't generate a response."
        except Exception as e:
            last_error = e
            err_str = str(e)
            is_retryable = any(code in err_str for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if is_retryable and attempt < MAX_RETRIES - 1:
                logger.warning(f"Gemini attempt {attempt + 1} failed, retrying in {delay}s...")
                await asyncio.sleep(delay)
            else:
                break
    raise last_error


def _convert_ogg_to_mp3(ogg_bytes: bytes) -> bytes:
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", "pipe:0", "-f", "mp3", "-ab", "128k", "pipe:1"],
        input=ogg_bytes,
        capture_output=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()[:200]}")
    return result.stdout


def _parse_duration(time_str: str) -> int | None:
    total = 0
    matches = re.findall(r"(\d+)\s*([smhd])", time_str.lower())
    if not matches:
        return None
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    for value, unit in matches:
        total += int(value) * units[unit]
    return total if total > 0 else None


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    user_histories[user.id] = []
    await update.message.reply_text(
        f"Hi {user.first_name}! 👋 I'm your AI assistant powered by Gemini.\n\n"
        "I can help you with:\n"
        "💬 Chat — just send a message\n"
        "🎙 Voice — send a voice note to transcribe and reply\n"
        "🖼 Images — send a photo (optionally with a question)\n"
        "📄 Documents — send a PDF or text file to analyze\n\n"
        "Commands:\n"
        "/start — restart and clear history\n"
        "/clear — clear conversation history\n"
        "/summarize — summarize the conversation so far\n"
        "/export — download the full conversation as a text file\n"
        "/translate <language> — translate the last reply into any language\n"
        "/remind <time> <message> — set a reminder (e.g. /remind 30m Call the dentist)\n"
        "/help — show this message"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "I'm an AI assistant powered by Google Gemini.\n\n"
        "What I can do:\n"
        "💬 Answer questions and have conversations\n"
        "🎙 Transcribe voice — send a voice note, get a transcript + reply\n"
        "🖼 Analyze images — send any photo with an optional question\n"
        "📄 Read documents — send a PDF or text file (max 8 MB)\n"
        "   Supported: .pdf, .txt, .csv, .md, .json, .xml, .yaml, .py, .js, and more\n\n"
        "Commands:\n"
        "/start — restart and clear history\n"
        "/clear — clear conversation history\n"
        "/summarize — summarize the conversation so far\n"
        "/export — download the full conversation as a text file\n"
        "/translate <language> — translate the last reply into any language\n"
        "/remind <time> <message> — set a reminder (e.g. /remind 30m Call the dentist)\n"
        "/help — show this message"
    )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_histories[update.effective_user.id] = []
    await update.message.reply_text("Conversation history cleared! Let's start fresh. 🧹")


async def summarize(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    history = user_histories.get(user_id, [])
    text_turns = [p["text"] for entry in history for p in entry["parts"] if "text" in p]
    if not text_turns:
        await update.message.reply_text("There's nothing to summarize yet — send me some messages first!")
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    transcript = "\n".join(
        f"{'User' if e['role'] == 'user' else 'Assistant'}: {p['text']}"
        for e in history for p in e["parts"] if "text" in p
    )
    prompt = (
        "Please summarize the following conversation concisely. "
        "Highlight the main topics discussed, key questions asked, and important conclusions.\n\n"
        f"Conversation:\n{transcript}"
    )
    try:
        config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=8192)
        summary = await _gemini_with_retry([types.Content(role="user", parts=[types.Part(text=prompt)])], config)
        await update.message.reply_text(f"📝 Conversation Summary:\n\n{summary}")
    except Exception as e:
        logger.error(f"Error summarizing: {e}")
        await update.message.reply_text("⚠️ Couldn't generate a summary right now. Please try again.")


async def export(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    user = update.effective_user
    history = user_histories.get(user_id, [])
    text_turns = [p["text"] for entry in history for p in entry["parts"] if "text" in p]
    if not text_turns:
        await update.message.reply_text("There's nothing to export yet — send me some messages first!")
        return

    lines = [
        "Conversation Export",
        f"User: {user.full_name} (@{user.username or 'N/A'})",
        f"Exported: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        f"Messages: {len(history)}",
        "=" * 50,
        "",
    ]
    for entry in history:
        role = "You" if entry["role"] == "user" else "Assistant"
        for p in entry["parts"]:
            if "text" in p:
                lines += [f"[{role}]", p["text"], ""]

    file_bytes = io.BytesIO("\n".join(lines).encode("utf-8"))
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M")
    await context.bot.send_document(
        chat_id=update.effective_chat.id,
        document=file_bytes,
        filename=f"conversation_{timestamp}.txt",
        caption=f"📥 Your conversation ({len(history)} messages)",
    )


async def translate(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    if not context.args:
        await update.message.reply_text(
            "Please specify a language. Example:\n/translate Arabic\n/translate Spanish"
        )
        return

    target_language = " ".join(context.args).strip()
    history = user_histories.get(user_id, [])
    last_reply = next(
        (p["text"] for e in reversed(history) if e["role"] == "model" for p in e["parts"] if "text" in p),
        None,
    )
    if not last_reply:
        await update.message.reply_text("There's no reply to translate yet — send me a message first!")
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    prompt = f"Translate the following text into {target_language}. Output only the translation.\n\n{last_reply}"
    try:
        config = types.GenerateContentConfig(max_output_tokens=8192)
        translation = await _gemini_with_retry([types.Content(role="user", parts=[types.Part(text=prompt)])], config)
        await update.message.reply_text(f"🌐 {target_language}:\n\n{translation}")
    except Exception as e:
        logger.error(f"Error translating: {e}")
        await update.message.reply_text("⚠️ Couldn't translate right now. Please try again.")


async def _send_reminder(context, chat_id: int, text: str, seconds: int) -> None:
    await asyncio.sleep(seconds)
    await context.bot.send_message(chat_id=chat_id, text=f"⏰ Reminder: {text}")


async def remind(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args or len(context.args) < 2:
        await update.message.reply_text(
            "Usage: /remind <time> <message>\n\n"
            "Time formats: 30s, 10m, 2h, 1d, 1h30m\n\n"
            "Example: /remind 1h30m Call the dentist"
        )
        return

    time_str = context.args[0]
    reminder_text = " ".join(context.args[1:])
    seconds = _parse_duration(time_str)

    if seconds is None:
        await update.message.reply_text("Couldn't understand that time. Try: 30s, 10m, 2h, 1d, 1h30m")
        return
    if seconds > 7 * 86400:
        await update.message.reply_text("Reminders can be set for up to 7 days maximum.")
        return

    asyncio.create_task(_send_reminder(context, update.effective_chat.id, reminder_text, seconds))

    if seconds < 60:
        human = f"{seconds}s"
    elif seconds < 3600:
        m, s = divmod(seconds, 60)
        human = f"{m}m" + (f" {s}s" if s else "")
    elif seconds < 86400:
        h, r = divmod(seconds, 3600)
        human = f"{h}h" + (f" {r // 60}m" if r // 60 else "")
    else:
        d, r = divmod(seconds, 86400)
        human = f"{d}d" + (f" {r // 3600}h" if r // 3600 else "")

    await update.message.reply_text(f"✅ Reminder set for {human}:\n\"{reminder_text}\"")


async def _ask_gemini(user_id: int, new_entry: dict, save_to_history: bool = True) -> str:
    if user_id not in user_histories:
        user_histories[user_id] = []
    if save_to_history:
        user_histories[user_id].append(new_entry)

    history_to_send = user_histories[user_id] if save_to_history else user_histories[user_id] + [new_entry]

    contents = []
    for entry in history_to_send:
        parts = []
        for p in entry["parts"]:
            if "text" in p:
                parts.append(types.Part(text=p["text"]))
            elif "inline_data" in p:
                parts.append(types.Part(
                    inline_data=types.Blob(mime_type=p["inline_data"]["mime_type"], data=p["inline_data"]["data"])
                ))
        contents.append(types.Content(role=entry["role"], parts=parts))

    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=8192)
    reply = await _gemini_with_retry(contents, config)

    user_histories[user_id].append({"role": "model", "parts": [{"text": reply}]})
    if len(user_histories[user_id]) > 40:
        user_histories[user_id] = user_histories[user_id][-40:]
    return reply


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    try:
        reply = await _ask_gemini(update.effective_user.id, {"role": "user", "parts": [{"text": update.message.text}]})
        await update.message.reply_text(reply)
    except Exception as e:
        logger.error(f"Error generating response: {e}")
        await update.message.reply_text("⚠️ Gemini is under high load right now. Please try again in a few seconds.")


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    caption = update.message.caption or "What's in this image? Describe it in detail."
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    try:
        photo_file = await context.bot.get_file(update.message.photo[-1].file_id)
        photo_bytes = await photo_file.download_as_bytearray()
        parts = [
            {"inline_data": {"mime_type": "image/jpeg", "data": bytes(photo_bytes)}},
            {"text": caption},
        ]
        reply = await _ask_gemini(update.effective_user.id, {"role": "user", "parts": parts})
        await update.message.reply_text(reply)
    except Exception as e:
        logger.error(f"Error processing photo: {e}")
        await update.message.reply_text("⚠️ Couldn't analyze the image right now. Please try again.")


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    voice = update.message.voice or update.message.audio
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
    await update.message.reply_text("🎙 Processing your voice message...")
    try:
        voice_file = await context.bot.get_file(voice.file_id)
        ogg_bytes = await voice_file.download_as_bytearray()
        loop = asyncio.get_event_loop()
        mp3_bytes = await loop.run_in_executor(None, _convert_ogg_to_mp3, bytes(ogg_bytes))
        entry = {
            "role": "user",
            "parts": [
                {"inline_data": {"mime_type": "audio/mp3", "data": mp3_bytes}},
                {"text": "The user sent a voice message. First provide a Transcript:, then a Reply:"},
            ],
        }
        reply = await _ask_gemini(user_id, entry, save_to_history=False)
        user_histories.setdefault(user_id, []).append(
            {"role": "user", "parts": [{"text": f"[Voice] {reply.split('Reply:')[0].replace('Transcript:', '').strip()}"}]}
        )
        user_histories[user_id].append({"role": "model", "parts": [{"text": reply}]})
        if len(user_histories[user_id]) > 40:
            user_histories[user_id] = user_histories[user_id][-40:]
        await update.message.reply_text(reply)
    except Exception as e:
        logger.error(f"Error processing voice: {e}")
        await update.message.reply_text("⚠️ Couldn't process that voice message. Please try again.")


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    document = update.message.document
    caption = update.message.caption or ""
    file_name = document.file_name or "document"
    mime_type = document.mime_type or ""
    _, ext = os.path.splitext(file_name.lower())

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    if document.file_size and document.file_size > MAX_FILE_BYTES:
        await update.message.reply_text(
            f"Sorry, that file is too large ({document.file_size // (1024*1024)} MB). Max is 8 MB."
        )
        return

    is_pdf = mime_type in SUPPORTED_PDF_MIME or ext == ".pdf"
    is_text = ext in SUPPORTED_TEXT_EXTENSIONS or mime_type.startswith("text/")

    if not is_pdf and not is_text:
        await update.message.reply_text(
            f"Sorry, I can't read {ext or mime_type or 'that file type'}.\n\n"
            "Supported: .pdf, .txt, .csv, .md, .json, .xml, .yaml, .py, .js, and more"
        )
        return

    try:
        doc_file = await context.bot.get_file(document.file_id)
        file_bytes = await doc_file.download_as_bytearray()

        if is_pdf:
            prompt = caption or f'Analyze this PDF "{file_name}" and summarize its key contents.'
            entry = {
                "role": "user",
                "parts": [
                    {"inline_data": {"mime_type": "application/pdf", "data": bytes(file_bytes)}},
                    {"text": prompt},
                ],
            }
            await update.message.reply_text(f"📄 Reading your PDF ({file_name})...")
        else:
            try:
                text_content = file_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text_content = file_bytes.decode("latin-1", errors="replace")
            prompt = (
                f'File: "{file_name}"\n\nContents:\n```\n{text_content}\n```\n\n'
                + (caption or "Analyze this file and summarize its key contents.")
            )
            entry = {"role": "user", "parts": [{"text": prompt}]}
            await update.message.reply_text(f"📄 Reading your file ({file_name})...")

        reply = await _ask_gemini(user_id, entry, save_to_history=False)
        await update.message.reply_text(reply)
    except Exception as e:
        logger.error(f"Error processing document: {e}")
        await update.message.reply_text("⚠️ Couldn't read that document right now. Please try again.")


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    logger.error(f"Update {update} caused error {context.error}")


def _build_application() -> Application:
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("clear", clear))
    app.add_handler(CommandHandler("summarize", summarize))
    app.add_handler(CommandHandler("export", export))
    app.add_handler(CommandHandler("translate", translate))
    app.add_handler(CommandHandler("remind", remind))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.AUDIO, handle_voice))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_error_handler(error_handler)
    return app


def _run_bot_loop(loop: asyncio.AbstractEventLoop) -> None:
    asyncio.set_event_loop(loop)
    loop.run_forever()


async def _start_webhook(app: Application, webhook_url: str) -> None:
    await app.initialize()
    await app.bot.set_webhook(url=f"{webhook_url}/webhook")
    await app.start()
    logger.info(f"Webhook set to {webhook_url}/webhook")


def main() -> None:
    global bot_application, bot_loop

    application = _build_application()
    bot_application = application

    if WEBHOOK_URL:
        logger.info("Starting in WEBHOOK mode")
        loop = asyncio.new_event_loop()
        bot_loop = loop
        threading.Thread(target=_run_bot_loop, args=(loop,), daemon=True).start()
        asyncio.run_coroutine_threadsafe(_start_webhook(application, WEBHOOK_URL), loop).result(timeout=30)
        logger.info(f"Flask listening on port {PORT}")
        flask_app.run(host="0.0.0.0", port=PORT)
    else:
        logger.info("Starting in POLLING mode (local dev)")
        application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
