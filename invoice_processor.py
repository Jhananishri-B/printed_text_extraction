import cv2
import pytesseract
import json
import requests
import numpy as np
from PIL import Image
import fitz
import re
import os

class InvoiceProcessor:
    def __init__(self, tesseract_path=None):
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        else:
            # Try to auto-detect tesseract on Windows
            try:
                pytesseract.get_tesseract_version()
            except:
                # Common Windows installation paths
                possible_paths = [
                    r'C:\Program Files\Tesseract-OCR\tesseract.exe',
                    r'C:\Users\*\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        pytesseract.pytesseract.tesseract_cmd = path
                        break
    
    def pdf_to_image(self, pdf_path, dpi=300):
        """Convert PDF to high-resolution image"""
        print(f"Converting PDF to image with DPI: {dpi}")
        try:
            doc = fitz.open(pdf_path)
            pix = doc[0].get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72))
            img_data = pix.tobytes("png")
            doc.close()
            
            # Convert to OpenCV format
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            print("PDF conversion successful")
            return img
        except Exception as e:
            print(f"Error converting PDF: {e}")
            return None
    
    def preprocess_image(self, image):
        """Preprocess image for better OCR results"""
        print("Preprocessing image...")
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Apply noise removal
            denoised = cv2.medianBlur(gray, 3)
            
            # Apply thresholding
            _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Optional: Scale image for better OCR
            scale_percent = 150  # percent of original size
            width = int(thresh.shape[1] * scale_percent / 100)
            height = int(thresh.shape[0] * scale_percent / 100)
            dim = (width, height)
            resized = cv2.resize(thresh, dim, interpolation=cv2.INTER_LINEAR)
            
            print("Image preprocessing completed")
            return resized
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return image
    
    def extract_text_with_tesseract(self, image):
        """Extract text using Tesseract OCR with optimized settings"""
        print("Extracting text with Tesseract...")
        try:
            # Multiple configurations to try
            configs = [
                r'--oem 3 --psm 6',  # Uniform block of text
                r'--oem 3 --psm 4',  # Single column of text
                r'--oem 3 --psm 3'   # Fully automatic page segmentation
            ]
            
            best_text = ""
            for config in configs:
                text = pytesseract.image_to_string(image, config=config, lang='eng')
                if len(text.strip()) > len(best_text.strip()):
                    best_text = text
            
            print(f"Text extraction completed. Extracted {len(best_text)} characters")
            return best_text
        except Exception as e:
            print(f"Error with OCR: {e}")
            return ""
    
    def clean_extracted_text(self, text):
        """Clean and format the extracted text"""
        print("Cleaning extracted text...")
        # Remove extra whitespace but preserve structure
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Clean the line but preserve meaningful content
            line = re.sub(r'\s+', ' ', line).strip()
            if line and len(line) > 1:  # Keep lines with at least 2 characters
                cleaned_lines.append(line)
        
        cleaned_text = '\n'.join(cleaned_lines)
        print(f"Cleaning completed. {len(cleaned_lines)} lines remaining")
        return cleaned_text
    
    def process_with_ollama(self, text, model="llama3.1"):
        """Use Ollama to structure the extracted text into JSON format"""
        print(f"Processing with Ollama using model: {model}")
        
        prompt = f"""
        Analyze this hotel invoice text and extract all information into a structured JSON format.
        Be precise with numbers, dates, and amounts.

        INVOICE TEXT:
        {text}

        Extract the following structured information:

        {{
            "hotel_details": {{
                "name": "extract hotel name",
                "address": "full address",
                "phone": "phone number", 
                "fax": "fax number",
                "website": "website URL",
                "gstin": "GSTIN number",
                "state": "state name"
            }},
            "invoice_details": {{
                "reservation_number": "reservation number",
                "bill_number": "bill number",
                "gst_bill_number": "GST bill number", 
                "bill_date": "bill date in DD/MM/YYYY format",
                "bill_time": "bill time if available"
            }},
            "company_details": {{
                "name": "company name",
                "gst_number": "company GST number",
                "contact_number": "company contact number",
                "email": "company email", 
                "address": "company address"
            }},
            "guest_details": {{
                "name": "guest full name",
                "gst_number": "guest GST number if different",
                "contact_number": "guest contact number",
                "email": "guest email"
            }},
            "function_details": {{
                "venue": "function venue",
                "function_name": "name of function",
                "start_date": "start date",
                "start_time": "start time", 
                "end_date": "end date",
                "end_time": "end time",
                "hall_charges": "hall charges amount as number",
                "pax_rate": "per person rate as number",
                "actual_pax": "number of people as integer"
            }},
            "line_items": [
                {{
                    "quantity": "quantity as integer",
                    "description": "item description",
                    "sac_hsn_code": "SAC/HSN code", 
                    "rate": "rate per unit as number",
                    "value": "total value as number"
                }}
            ],
            "tax_breakdown": {{
                "bill_amount": "subtotal before tax as number",
                "cgst": {{
                    "rate": "CGST rate as number",
                    "amount": "CGST amount as number"
                }},
                "sgst": {{
                    "rate": "SGST rate as number", 
                    "amount": "SGST amount as number"
                }},
                "service_charge": {{
                    "rate": "service charge rate as number",
                    "amount": "service charge amount as number"
                }},
                "total_amount": "final total amount as number"
            }},
            "amount_in_words": "total amount written in words"
        }}

        Return ONLY valid JSON. No additional text or explanations.
        Ensure all number fields are actual numbers (not strings).
        """
        
        try:
            response = requests.post(
                'http://localhost:11434/api/generate',
                json={
                    'model': model,
                    'prompt': prompt,
                    'stream': False
                },
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                print("Ollama response received successfully")
                return result['response']
            else:
                print(f"Ollama API error: {response.status_code}")
                print(f"Response: {response.text}")
                return None
                
        except requests.exceptions.ConnectionError:
            print("❌ Cannot connect to Ollama. Make sure Ollama is running on localhost:11434")
            print("💡 Run: ollama serve")
            return None
        except Exception as e:
            print(f"Error calling Ollama: {e}")
            return None
    
    def safe_json_parse(self, json_string):
        """Safely parse JSON string, handling common issues"""
        print("Parsing JSON response...")
        try:
            # Remove any markdown code blocks
            json_string = re.sub(r'```json|```', '', json_string).strip()
            
            # Fix common JSON issues
            json_string = re.sub(r',\s*}', '}', json_string)  # Remove trailing commas
            json_string = re.sub(r',\s*]', ']', json_string)  # Remove trailing commas in arrays
            
            parsed_data = json.loads(json_string)
            print("JSON parsing successful")
            return parsed_data
        except json.JSONDecodeError as e:
            print(f"JSON parsing error: {e}")
            # Try to extract JSON from the response
            start_idx = json_string.find('{')
            end_idx = json_string.rfind('}') + 1
            if start_idx != -1 and end_idx != 0:
                try:
                    extracted = json_string[start_idx:end_idx]
                    return json.loads(extracted)
                except Exception as inner_e:
                    print(f"Failed to extract JSON: {inner_e}")
            return None
    
    def enhanced_direct_parsing(self, text):
        """Enhanced direct parsing as fallback"""
        print("Using enhanced direct parsing...")
        data = {
            "hotel_details": {},
            "invoice_details": {},
            "company_details": {},
            "guest_details": {},
            "function_details": {},
            "line_items": [],
            "tax_breakdown": {},
            "amount_in_words": ""
        }
        
        lines = text.split('\n')
        
        # Parse hotel details
        for i, line in enumerate(lines):
            if "JMJ HOUSE" in line:
                data["hotel_details"]["name"] = "JMJ HOUSE"
                if i + 1 < len(lines):
                    data["hotel_details"]["address"] = lines[i] + " " + lines[i+1]
            
            if "GSTIN:" in line:
                gstin_match = re.search(r'GSTIN:\s*([A-Z0-9]+)', line)
                if gstin_match:
                    data["hotel_details"]["gstin"] = gstin_match.group(1)
            
            if "Phone:" in line:
                phone_match = re.search(r'Phone:\s*([\d]+)', line)
                if phone_match:
                    data["hotel_details"]["phone"] = phone_match.group(1)
        
        # Parse invoice numbers
        for line in lines:
            if "Res No #" in line:
                res_match = re.search(r'Res No #\s*:\s*(\d+)', line)
                if res_match:
                    data["invoice_details"]["reservation_number"] = res_match.group(1)
            
            if "Bill No" in line and "GST Bill No" not in line:
                bill_match = re.search(r'Bill No\s*:\s*(\d+)', line)
                if bill_match:
                    data["invoice_details"]["bill_number"] = bill_match.group(1)
            
            if "GST Bill No" in line:
                gst_bill_match = re.search(r'GST Bill No\s*:\s*([\w/]+)', line)
                if gst_bill_match:
                    data["invoice_details"]["gst_bill_number"] = gst_bill_match.group(1)
        
        # Parse amounts
        amount_pattern = r'(\d{1,3}(?:,\d{3})*\.\d{2})'
        for i, line in enumerate(lines):
            if "Total Amount with Taxes" in line:
                amounts = re.findall(amount_pattern, line)
                if amounts:
                    data["tax_breakdown"]["total_amount"] = float(amounts[-1].replace(',', ''))
            
            if "Amount in Words:" in line or "Rupees" in line:
                data["amount_in_words"] = line.split(":")[-1].strip() if ":" in line else line
        
        return data
    
    def process_invoice(self, file_path, use_ollama=True, ollama_model="llama3.1"):
        """Main processing pipeline"""
        print("=" * 60)
        print("🚀 STARTING INVOICE PROCESSING PIPELINE")
        print("=" * 60)
        
        try:
            # Step 1: Load and convert document
            if file_path.lower().endswith('.pdf'):
                image = self.pdf_to_image(file_path)
                if image is None:
                    raise Exception("Failed to convert PDF to image")
            else:
                image = cv2.imread(file_path)
                if image is None:
                    raise Exception("Failed to load image file")
            
            # Step 2: Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Step 3: Extract text
            extracted_text = self.extract_text_with_tesseract(processed_image)
            
            if not extracted_text.strip():
                raise Exception("No text extracted from the image")
            
            # Step 4: Clean text
            cleaned_text = self.clean_extracted_text(extracted_text)
            
            print("\n" + "=" * 50)
            print("📄 EXTRACTED TEXT")
            print("=" * 50)
            print(cleaned_text)
            print("=" * 50 + "\n")
            
            final_data = {}
            
            # Step 5: Process with Ollama or direct parsing
            if use_ollama:
                structured_data = self.process_with_ollama(cleaned_text, ollama_model)
                
                if structured_data:
                    parsed_data = self.safe_json_parse(structured_data)
                    if parsed_data:
                        final_data = parsed_data
                        print("✅ Successfully processed with Ollama")
                    else:
                        print("⚠️ Ollama response parsing failed, using enhanced direct parsing")
                        final_data = self.enhanced_direct_parsing(cleaned_text)
                else:
                    print("⚠️ Ollama processing failed, using enhanced direct parsing")
                    final_data = self.enhanced_direct_parsing(cleaned_text)
            else:
                final_data = self.enhanced_direct_parsing(cleaned_text)
                print("✅ Successfully processed with direct parsing")
            
            return final_data, cleaned_text
            
        except Exception as e:
            print(f"❌ Error in processing pipeline: {e}")
            return {}, ""

def check_ollama_models():
    """Check available Ollama models"""
    try:
        response = requests.get('http://localhost:11434/api/tags', timeout=10)
        if response.status_code == 200:
            models = response.json().get('models', [])
            print("Available Ollama models:")
            for model in models:
                print(f"  - {model['name']}")
            return [model['name'] for model in models]
        return []
    except:
        print("❌ Cannot connect to Ollama. Make sure it's running.")
        return []

def main():
    # Check available models
    available_models = check_ollama_models()
    
    # Initialize processor
    processor = InvoiceProcessor()
    
    # Process invoice
    file_path = "invoice_57.pdf"  # Change this to your file path
    
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        print("💡 Please make sure the invoice file exists in the current directory")
        return
    
    try:
        # Use Ollama if available, otherwise use direct parsing
        use_ollama = len(available_models) > 0
        ollama_model = available_models[0] if available_models else "llama3.1"
        
        if use_ollama:
            print(f"🤖 Using Ollama model: {ollama_model}")
        else:
            print("🔧 Using direct parsing (Ollama not available)")
        
        json_data, extracted_text = processor.process_invoice(
            file_path, 
            use_ollama=use_ollama,
            ollama_model=ollama_model
        )
        
        # Save results
        output_filename = "invoice_data.json"
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n🎉 PROCESSING COMPLETE!")
        print(f"💾 JSON data saved to: {output_filename}")
        
        # Print the JSON data
        print("\n📋 EXTRACTED STRUCTURED DATA:")
        print(json.dumps(json_data, indent=2, ensure_ascii=False))
        
        # Save extracted text for reference
        with open("extracted_text.txt", 'w', encoding='utf-8') as f:
            f.write(extracted_text)
        print(f"\n📝 Raw extracted text saved to: extracted_text.txt")
        
    except Exception as e:
        print(f"❌ Error processing invoice: {e}")

if __name__ == "__main__":
    main()