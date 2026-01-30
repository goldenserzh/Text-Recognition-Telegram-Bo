import asyncio
import logging
from aiogram import Bot, Dispatcher, types, F
from aiogram.types import Message, ReplyKeyboardMarkup, KeyboardButton
from aiogram.filters import Command

import config
from neural_network import classifier

logging.basicConfig(level=logging.INFO)
bot = Bot(token=config.BOT_TOKEN)
dp = Dispatcher()

start_keyboard = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text="ℹ️ Помощь")]
    ],
    resize_keyboard=True
)

@dp.message(Command("start"))
async def start_handler(message: Message):
    text = "👋 Привет! Я бот для распознавания жестового языка."
    await message.answer(text, reply_markup=start_keyboard)

@dp.message(F.text == "ℹ️ Помощь")
async def help_handler(message: Message):
    text = "Отправьте жест в виде фото, чтобы получить предсказанный жест."
    await message.answer(text)

@dp.message(F.photo)
async def handle_photo(message: Message):
    try:        
        file_id = message.photo[-1].file_id
        file = await bot.get_file(file_id)
        photo_bytes = await bot.download_file(file.file_path)
        
        predicted_class, confidence = classifier.predict(photo_bytes.read())
        
        response = f"📝 Жест: {config.GESTURE_CLASSES[predicted_class]}\n🎯 Точность: {confidence:.1%}"
        await message.answer(response)
        
    except Exception as e:
        await message.answer("Ошибка обработки фото")

@dp.message()
async def other_messages(message: Message):
    await message.answer("Используйте кнопки или отправьте фото")

async def main():
    logging.info("Бот запущен!")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())