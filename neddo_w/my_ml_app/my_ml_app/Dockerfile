# 1. Start with an official lightweight Python image
FROM python:3.11-slim

# 2. Set the working folder inside the container
WORKDIR /app

# 3. Copy your requirements and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the rest of your app files (streamlit.py, segment_sample.csv) into the container
COPY . .

# 5. Open the port Streamlit uses
EXPOSE 8501

# 6. Command to run the app when the container starts
CMD ["streamlit", "run", "streamlit.py", "--server.port=8501", "--server.address=0.0.0.0"]
