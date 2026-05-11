class SharedMemoryFrameReader:
    def __init__(self, name:str):
        self.name = name

    def read_frame(self):
        raise NotImplementedError('Shared Memory has yet to be implemented')