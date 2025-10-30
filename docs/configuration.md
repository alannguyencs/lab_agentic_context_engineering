# ACE Nutrition Analysis Configuration

## Environment Variables

Create a `.env` file in the project root with the following variables:

```bash
# Gemini API Configuration
GEMINI_API_KEY=your-gemini-api-key-here

# Training Configuration
NUM_EPOCHS=10  # 10 epochs, each with 10 random training samples
MAX_REQUESTS_PER_MINUTE=8
```

## Configuration Options

### Required Variables

- **`GEMINI_API_KEY`**: Your Gemini API key from Google AI Studio
  - Get it from: https://aistudio.google.com/app/apikey
  - Required for all API calls

### Optional Variables

- **`NUM_EPOCHS`**: Number of training epochs (default: 10)
  - Each epoch randomly samples 10 dishes from the training pool
  - Test set (20 dishes) remains fixed across all epochs
  - Higher values = more training, longer runtime
  - Recommended: 10 for standard training

- **`MAX_REQUESTS_PER_MINUTE`**: API rate limit (default: 8)
  - Conservative limit to avoid quota issues
  - Gemini free tier: 10 requests/minute
  - Paid tier: higher limits available

- **`DEBUG_MODE`**: Enable debug mode (default: false)
  - When true: Uses only 10 training samples for faster testing
  - Useful for development and debugging
  - Significantly reduces API calls and training time

- **`BATCH_SIZE`**: Number of training samples per playbook update (default: 4)
  - Smaller values = more frequent playbook updates, faster learning
  - Larger values = fewer updates, more stable learning
  - Recommended: 4 for optimal balance between learning speed and stability

### Playbook Management

- **`REFINEMENT_FREQUENCY`**: How often to run de-duplication (default: 5)
  - Runs after every N curator updates
  - Lower values = more frequent cleanup, higher API costs
  - Higher values = less frequent cleanup, potential redundancy

- **`SUCCESS_THRESHOLD_MAPE`**: MAPE threshold for "successful" predictions (default: 50.0)
  - Used to determine if bullets were helpful or harmful
  - Lower values = stricter success criteria

## Setup Instructions

1. **Install dependencies**:
   ```bash
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Create .env file**:
   ```bash
   cp docs/.env.example .env
   # Edit .env with your API key
   ```

3. **Run training**:
   ```bash
   source venv/bin/activate
   python scripts/s251023_1430_ace_nutrition_training.py
   ```

## Example .env File

```bash
# Copy this to .env and fill in your values
GEMINI_API_KEY=AIzaSyC...
NUM_EPOCHS=10
MAX_REQUESTS_PER_MINUTE=8
DEBUG_MODE=false
BATCH_SIZE=1
```

## Troubleshooting

### API Key Issues
- Ensure your API key is valid and has quota remaining
- Check that the key has access to Gemini 2.0 Flash models

### Rate Limiting
- If you get 429 errors, reduce `MAX_REQUESTS_PER_MINUTE`
- Free tier has strict limits, consider upgrading for production use

### Memory Issues
- Reduce `NUM_EPOCHS` for testing
- The system processes 10 dishes per training epoch and 20 test dishes
