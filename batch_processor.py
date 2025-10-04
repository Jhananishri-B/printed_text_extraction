import os
import glob
from invoice_processor import InvoiceProcessor

def process_multiple_invoices(folder_path="invoices", output_folder="output"):
    """Process multiple invoices in a folder"""
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    processor = InvoiceProcessor()
    
    # Find all PDF and image files
    supported_formats = ['*.pdf', '*.jpg', '*.jpeg', '*.png', '*.tiff']
    files = []
    for format in supported_formats:
        files.extend(glob.glob(os.path.join(folder_path, format)))
    
    print(f"Found {len(files)} files to process")
    
    results = {}
    for file_path in files:
        print(f"\n{'='*50}")
        print(f"Processing: {os.path.basename(file_path)}")
        print(f"{'='*50}")
        
        try:
            json_data, extracted_text = processor.process_invoice(file_path)
            
            # Save individual results
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            output_file = os.path.join(output_folder, f"{base_name}.json")
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            results[base_name] = {
                "status": "success",
                "output_file": output_file,
                "data": json_data
            }
            
            print(f"✅ Successfully processed: {base_name}")
            
        except Exception as e:
            print(f"❌ Failed to process {file_path}: {e}")
            results[os.path.basename(file_path)] = {
                "status": "error",
                "error": str(e)
            }
    
    # Save summary
    summary_file = os.path.join(output_folder, "processing_summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n🎊 Batch processing complete!")
    print(f"📁 Results saved in: {output_folder}")
    print(f"📊 Summary: {summary_file}")

if __name__ == "__main__":
    process_multiple_invoices()