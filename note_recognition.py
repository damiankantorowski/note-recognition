from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import QMainWindow, QApplication, QFileDialog, QLabel
from PyQt5 import QtGui, uic
import sys
import os.path
import numpy as np
import scipy
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import pyaudio
import wave

FormClass = uic.loadUiType("main.ui")[0]

class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        self.axes.set_xlim([10, 8000])
        super(MplCanvas, self).__init__(fig)
        
class Window(QMainWindow, FormClass):
    def __init__(self, parent=None):
        QMainWindow.__init__(self, parent)
        self.setupUi(self)
        self.canvas = MplCanvas(self)
        self.worker = None
        self.gridLayout.addWidget(self.canvas, 0, 0, 1, 1)

    def choose_file(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self,"Choose file", "","Sound Files (*.wav)", options=options)
        if file_path:
            self.file_path.setText(os.path.basename(file_path))
            note_recognizer = NoteRecognizer()
            self.update_screen(note_recognizer.analyze_file(file_path))
            
    def start_listening(self):
        self.file_path.setText('Listening...')
        self.worker = WorkerThread()
        self.worker.start()
        self.worker.current_data.connect(self.update_screen)
        
    def stop_listening(self):
        self.file_path.setText('Choose file or start recording')
        if self.worker and self.worker.isRunning():
            self.worker.terminate()
            self.worker.current_data.disconnect(self.update_screen)
        
    def update_screen(self, current_data):
        for label in self.findChildren(QLabel):
            label.setFont(QtGui.QFont("MS Shell Dlg 2",20))
            label.setStyleSheet("color: black")
            if label.text() in current_data[0]:
                label.setFont(QtGui.QFont("MS Shell Dlg 2",20,weight=QtGui.QFont.Bold))
                if label.text() == current_data[1]:
                    label.setStyleSheet("color: red")   
        
        y = current_data[2]
        x = np.linspace(0, 44100, len(y))
        self.canvas.axes.clear()
        self.canvas.axes.plot(x, y)
        xmax = x[np.argmax(y)]
        ymax = max(y)
        self.canvas.axes.set_xlim([100, 2000])
        self.canvas.axes.annotate('{:.2f} Hz'.format(xmax), xy=(xmax, ymax), xytext=(xmax, ymax*0.95))
        self.canvas.draw()

class WorkerThread(QThread):
    current_data = pyqtSignal(tuple)
    def run(self):
        file_path = os.path.join(os.path.dirname(__file__), 'recordings', 'live.wav')
        while True:
            audio = pyaudio.PyAudio()
            stream = audio.open(format=pyaudio.paInt16, 
                                channels=1, 
                                rate=44100, 
                                input=True, 
                                frames_per_buffer=1024)
            frames = [stream.read(1024) for _ in range(int(44100 / 1024))]
            stream.stop_stream()
            stream.close()
            audio.terminate()
            file = wave.open(file_path, 'wb')
            file.setnchannels(1)
            file.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
            file.setframerate(44100)
            file.writeframes(b''.join(frames))
            file.close()
            note_recognizer = NoteRecognizer()
            self.current_data.emit(note_recognizer.analyze_file(file_path))

class NoteRecognizer():
    def __init__(self):
        self.note_names = ('C','C#','D','D#','E','F','F#','G','G#','A','A#','B')
    def frequency_to_note(self, f):
        #Source: https://newt.phys.unsw.edu.au/jw/notes.html
        if f > 0:
            n = int(round(69 + 12 * np.log2(f / 440.0)))
            return self.note_names[n % 12]
        return '-'
    def analyze_file(self, file_path, precision=0.1, threshold=20000):
        found_notes = set()
        rate, data = scipy.io.wavfile.read(file_path)
        duration = len(data)/rate
        step = int(len(data)//(duration//precision))        
        if len(data.shape) == 2:
            data = data.sum(axis=1) / 2
        all_amplitudes = abs(scipy.fft.fft(data))
        all_frequencies = scipy.fftpack.fftfreq(data.size, d=1/rate)
        max_amplitude = max(all_amplitudes)
        if max_amplitude < threshold:
            return (found_notes, '-', all_amplitudes)
        peak_note = self.frequency_to_note(all_frequencies[np.where(all_amplitudes == max_amplitude)[0][0]])
        for i in range(0, len(data)-step, step):
            signal = data[i:i+step]
            frequencies = scipy.fftpack.fftfreq(signal.size, d=1/rate)
            amplitudes = abs(scipy.fft.fft(signal))
            max_amp = max(amplitudes)
            local_peek = frequencies[np.where(amplitudes == max_amp)[0][0]]
            if max_amp >= threshold:
                found_notes.add(self.frequency_to_note(local_peek))
        return (found_notes, peak_note, all_amplitudes)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec())
    