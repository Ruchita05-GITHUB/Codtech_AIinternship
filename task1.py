import os
import warnings

# Suppress background technical logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
warnings.filterwarnings("ignore")

# Using direct model loading to bypass the "Unknown Task" error
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    clear_screen()
    print("="*50)
    print("TEXT SUMMARIZATION TOOL")
    print("="*50)
    print("Loading AI Model... (Bypassing Registry)")
    
    try:
        # Loading T5-Small directly ensures it works even if 'summarization' task is bugged
        model_name = "t5-small"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        while True:
            # Your required 3-choice menu
            print("\nMAIN MENU:")
            print("1. ENTER TEXT")
            print("2. FILE PATH")
            print("3. EXIT")
            
            choice = input("\nSelect an option (1-3): ")
            
            content = ""
            if choice == '1':
                content = input("\nPaste your article/paragraph and press Enter:\n")
            elif choice == '2':
                # Example: AI.pdf or any .txt file
                file_path = input("\nEnter the file path (e.g., AI.txt): ").strip()
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                except FileNotFoundError:
                    print(f"\n[Error]: File not found at {file_path}")
                    continue
            elif choice == '3':
               
                break
            else:
                continue

            if len(content.split()) < 15:
                print("\n[Notice]: Input too short for a meaningful summary.")
                continue

            print("\n--- GENERATING SUMMARY ---")
            
            # NLP Technique: Explicit Task Prefixing
            input_text = "summarize: " + content
            inputs = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)
            
            # One-shot generation parameters for 2-3 impactful lines
            summary_ids = model.generate(
                inputs, 
                max_length=100, 
                min_length=40, 
                length_penalty=2.0, 
                num_beams=4, 
                early_stopping=True
            )
            
            summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            
            print("\n" + "*"*50)
            print(f"RESULT:\n{summary}")
            print("*"*50)
            
    except Exception as e:
        print(f"\n[System Error]: {e}")

if __name__ == "__main__":
    main()