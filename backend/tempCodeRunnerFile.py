    last_text = text
        cool_down = 15  # frames
        print(f"[ANPR] {text}")
        save_plate_to_db(text)   # <--- Save to DB