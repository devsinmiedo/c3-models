Import("env")

env.Depends("$BUILD_DIR/src/weights.S.o", "../artifacts/model.bin")
