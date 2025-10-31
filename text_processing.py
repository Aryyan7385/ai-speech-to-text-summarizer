from transformers import pipeline

def summarize_text(long_text):
    """
    Summarizes the given text using a pre-trained BART model.
    """
    print("Loading summarization model...")
    try:
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        
        print("Generating summary...")
        # Note: Truncating input to avoid errors with very long text
        # A more advanced solution would process in chunks.
        max_chunk_length = 1024 
        summary = summarizer(long_text[:max_chunk_length], max_length=150, min_length=30, do_sample=False)
        
        return summary[0]['summary_text']
    except Exception as e:
        return f"Error during summarization: {e}"


def extract_action_items(long_text):
    """
    Extracts potential action items from text using a zero-shot model.
    """
    print("Loading zero-shot classification model...")
    try:
        classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        
        # A simple way to split text into potential sentences
        sentences = [s.strip() for s in long_text.split('.') if len(s.strip()) > 10]
        
        if not sentences:
            return []

        candidate_labels = ["action item", "task assignment", "general discussion"]
        action_items = []
        
        print("Classifying sentences to find action items...")
        for sentence in sentences:
            result = classifier(sentence, candidate_labels)
            
            # Check if the top label is an action-oriented one with high confidence
            if (result['labels'][0] == "action item" or result['labels'][0] == "task assignment") and result['scores'][0] > 0.85:
                action_items.append(sentence)
                
        return action_items
    except Exception as e:
        print(f"Error extracting action items: {e}")
        return ["Error occurred during action item extraction."]