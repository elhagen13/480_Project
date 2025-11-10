cat > run_training.sh << 'EOF'
#!/bin/bash
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export KMP_INIT_AT_FORK=FALSE
source venv/bin/activate
python training.py
EOF

chmod +x run_training.sh