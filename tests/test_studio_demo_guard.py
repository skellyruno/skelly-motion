import unittest, subprocess, tempfile
from pathlib import Path
from studio_demo_guard import guarded_keep, parse_silence, detect_silence, protect_mixed_audio

class GuardTests(unittest.TestCase):
    def test_audible_untranscribed_demo(self):
        self.assertEqual(guarded_keep([(0,2),(8,10)], [], 10), [(0,10)])
    def test_only_measured_quiet_removed(self):
        self.assertEqual(guarded_keep([(0,2),(8,10)], [(3,7)], 10), [(0,3.35),(6.65,10)])
    def test_short_gap(self):
        self.assertEqual(guarded_keep([(0,2),(8,10)], [(4,5)], 10), [(0,10)])
    def test_bad_analysis(self):
        self.assertEqual(parse_silence('silence_start: 2', 10), [])
        self.assertEqual(parse_silence('silence_end: 2', 10), [])
        self.assertEqual(guarded_keep([(0,2),(8,10)], [(float('nan'),7)], 10), [(0,10)])
        self.assertEqual(guarded_keep([(-3,-1)], [(2,8)], 10), [(0,10)])
    def test_real_stereo_signal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.wav'
            # Right channel contains a quiet-but-audible 440Hz demo from 0-3 and 6-9s.
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',"aevalsrc=0|0.06*sin(2*PI*440*t)*not(between(t\\,3\\,6)):s=48000:d=9",'-y',str(p)],check=True)
            quiet=detect_silence(p,9)
            self.assertEqual(len(quiet),1)
            self.assertAlmostEqual(quiet[0][0],3,places=2)
            self.assertAlmostEqual(quiet[0][1],6,places=2)
            keep=protect_mixed_audio(p,[(0,1),(8,9)],9)
            self.assertEqual(len(keep),2)
            self.assertAlmostEqual(keep[0][1],3.35,places=2)
            self.assertAlmostEqual(keep[1][0],5.65,places=2)
            self.assertEqual(detect_silence(p,12), [])
            window=detect_silence(p,6,start=2)
            self.assertEqual(len(window),1)
            self.assertAlmostEqual(window[0][0],1,places=2)
            self.assertAlmostEqual(window[0][1],4,places=2)
    def test_missing_source_fails_closed(self):
        self.assertEqual(protect_mixed_audio(Path('/nonexistent.wav'),[(0,2),(8,10)],10),[(0,10)])

if __name__=='__main__': unittest.main()
