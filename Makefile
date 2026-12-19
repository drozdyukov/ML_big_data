PY = .localenv/bin/python
export JAVA_HOME := $(shell /usr/libexec/java_home -v 17 2>/dev/null || echo $$JAVA_HOME)
export SPARK_LOCAL_IP = 127.0.0.1
all: etl train report
.NOTPARALLEL:
etl:
	$(PY) monitor.py etl.py
train:
	$(PY) monitor.py train.py
report:
	$(PY) report.py
app:
	$(PY) -m streamlit run app.py --server.address localhost --server.headless true --browser.gatherUsageStats false
test:
	$(PY) -m unittest
.PHONY: all etl train report app test
