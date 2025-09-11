# GAMS-Nextmv

This repository contains two Streamlit apps that use the Nextmv Cloud platform to solve the [Cutting Stock](./cutstock-app.py) and [Traveling Salesman](./tsp-app.py) problems, modeled and solved in the backend with the GAMS [Control API](https://www.gams.com/latest/docs/API_PY_CONTROL.html) and [GAMSPy](https://gamspy.readthedocs.io/en/latest/), respectively.

## Usage

The `requirements.txt` file contains all necessary packages to run the application and can be installed by 

```bash
pip install -r requirements.txt
```

The streamlit application can then be run locally by the following command.

```bash
streamlit run <app-name>.py
```
The application should now be available at http://localhost:8501
