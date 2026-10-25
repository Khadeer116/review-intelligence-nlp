# Customer Review Intelligence System — NLP + MLOps

## 1. Project Overview

The Customer Review Intelligence System analyzes customer reviews using Natural Language Processing (NLP). It identifies product aspects such as price, quality, battery, sound, comfort, and delivery, and determines their sentiment as Positive, Negative, or Neutral.

The project combines machine learning, API development, containerization, experiment tracking, data versioning, and application monitoring.

### Technologies Used

- Python and Scikit-learn
- Natural Language Processing (NLP)
- FastAPI
- Streamlit
- Docker and Docker Compose
- Kubernetes
- Prometheus and Grafana
- MLflow and DVC
- Git and GitHub Actions

## 2. Download the Project

### Option 1: Download as a ZIP File

1. Open the GitHub repository: [Customer Review Intelligence System](https://github.com/Khadeer116/review-intelligence-nlp).
2. Click the green **Code** button.
3. Select **Download ZIP**.
4. Extract the ZIP file to your preferred location.
5. Open the extracted project folder in VS Code.

### Option 2: Clone Using Git

Make sure Git is installed, then open PowerShell or Anaconda Prompt and run:

```powershell
git clone https://github.com/Khadeer116/review-intelligence-nlp.git
cd review-intelligence-nlp
```

To open the project in VS Code:

```powershell
code .
```

## 3. Project Location and Environment

My development project location:

```text
E:\review-intelligence-nlp
```

Conda environment:

```text
review-mlops
```

These are the paths used on my development laptop. If you download the project to another computer, use the folder where you extracted or cloned it.

## 4. Requirements

Before starting the project, install or configure:

- Docker Desktop
- Git, if cloning the repository
- Anaconda or Miniconda, if running Python commands directly
- VS Code, recommended for development

Start Docker Desktop and wait until the Docker Engine is running.

## 5. Start the Project

### Step 1: Open Anaconda Prompt

Move to the project folder:

```powershell
E:
cd \review-intelligence-nlp
```

If your project is stored elsewhere, change the path accordingly.

### Step 2: Start Docker Compose

```powershell
docker compose up -d
```

This starts the API, Prometheus, and Grafana services defined in the Docker Compose configuration.

### Step 3: Rebuild When Required

If you have changed the Dockerfile, API code, or API dependencies, run:

```powershell
docker compose up -d --build
```

### Step 4: Check the Services

```powershell
docker compose ps
```

Check that the containers are running.

## 6. Open the Project Services

| Service | URL | Purpose |
|---|---|---|
| FastAPI | http://localhost:8000 | API home page |
| Swagger UI | http://localhost:8000/docs | Test review analysis |
| Prometheus | http://localhost:9090 | Inspect collected metrics |
| Grafana | http://localhost:3000 | View the monitoring dashboard |

## 7. Test Customer Review Analysis

1. Open [Swagger UI](http://localhost:8000/docs).
2. Expand `POST /analyze`.
3. Click **Try it out**.
4. Enter the following request:

```json
{
  "review": "The sound quality is excellent, but the price is too high."
}
```

5. Click **Execute**.
6. Review the API response.

The API returns the aspects detected in the review and their sentiment according to the project's current analysis logic.

Other available endpoints include:

- `GET /` — API home page
- `GET /health` — Health check
- `POST /analyze` — Analyze a customer review
- `GET /metrics` — Prometheus metrics

## 8. Monitor the Application

### Prometheus

Open [http://localhost:9090](http://localhost:9090) to inspect API metrics collected by Prometheus.

### Grafana

Open [http://localhost:3000](http://localhost:3000) and select the saved dashboard **Review Intelligence API Monitoring**.

The dashboard contains four panels:

1. Service Health
2. API Request Rate
3. API Response Time (95th Percentile)
4. API Server Error Rate

Send API requests and allow time for Prometheus to collect metrics and Grafana to display activity.

## 9. Kubernetes Deployment

The project includes Kubernetes configuration files in the `k8s/` folder.

Apply the deployment and service configurations:

```powershell
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl get pods
kubectl get services
```

For local API testing, use port forwarding:

```powershell
kubectl port-forward service/review-intelligence-service 8001:8000
```

Then open [http://localhost:8001/docs](http://localhost:8001/docs).

Keep the port-forwarding terminal open while testing. Kubernetes must be running, and the local cluster must have access to the project image.

## 10. MLflow and DVC

**MLflow:** Tracks and compares machine learning experiments. The project includes the `review-sentiment-model-comparison` experiment.

**DVC:** Manages dataset and pipeline versioning. The current development setup uses a local DVC storage location, which must be configured appropriately on another computer.

These tools are separate from the basic Docker Compose startup process.

## 11. Stop and Restart the Project

### Stop the Services

Run this from the project directory:

```powershell
docker compose down
```

This stops and removes the Compose containers and network. Named monitoring-data volumes are normally preserved.

Do not use `docker compose down -v` unless you intend to delete the associated Compose-managed volumes.

### Restart Later

1. Open Docker Desktop.
2. Open Anaconda Prompt.
3. Move to the project directory.
4. Run:

```powershell
E:
cd \review-intelligence-nlp
docker compose up -d
```

Open the service URLs listed in Section 6.

## 12. Important Notes

- Docker Desktop must be running before starting Docker Compose.
- Use the correct project directory on your computer.
- The Conda environment is needed for Python commands executed directly on your computer; the API container uses its own Python environment.
- Downloading the repository does not automatically guarantee that every dataset, model artifact, or local DVC file is available. Follow the project's data and artifact setup if any files are missing.
- Local testing does not require AWS.
- Keep credentials, API keys, and other secrets out of GitHub.

## 13. Future Improvements

- Train a dedicated aspect-based sentiment analysis model.
- Add more labeled aspect-level review data.
- Improve API validation and automated testing.
- Configure cloud-based data and artifact storage.
- Deploy the application to a cloud platform.
- Expand monitoring and alerting.

---

**Project:** Customer Review Intelligence System — NLP + MLOps  
**Type:** Final-Year College Project
