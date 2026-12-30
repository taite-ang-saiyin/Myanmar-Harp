import { useRef } from 'react';
import { ArrowRight, ChevronDown } from 'lucide-react';
import HarpArtwork, { type HarpHandle } from './HarpArtwork';
import PerformancePreview from '@/components/PerformancePreview';
import './hero.css';

const Hero = () => {
  const harp = useRef<HarpHandle>(null);
  return (
    <section id="home" aria-labelledby="hero-title" className="hero">
      <HarpArtwork ref={harp} />
      <div className="hero-content">
        <p className="eyebrow hero-kicker">
          <svg aria-hidden="true" width="36" height="24" viewBox="0 0 36 24" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round">
            <path d="M18 21Q10 14 18 2Q26 14 18 21ZM18 21Q8 21 6 7Q13 9 14.2 13M18 21Q28 21 30 7Q23 9 21.8 13"/>
            <path d="M18 21Q6 23 1 14L7.8 15.3M18 21Q30 23 35 14L28.2 15.3M18 21V10"/>
          </svg>
          String &amp; note detection
        </p>
        <h1 id="hero-title" className="font-display">
          Myanmar Harp <em>Analyzer</em>
        </h1>
        <p className="hero-copy">
          See which strings you played and when. Turn your saung-gauk video into a timeline of plucks and musical notes.
        </p>
        <div className="hero-actions">
          <a className="button-primary" href="/analyzer">
            Analyze video <span><ArrowRight size={18} aria-hidden="true" /></span>
          </a>
          <a className="button-glass" href="#workflow">
            How it works <ChevronDown size={17} aria-hidden="true" />
          </a>
        </div>
      </div>
      <div className="hero-player">
        <PerformancePreview onPluck={stringId => harp.current?.pluck(stringId)} />
      </div>
    </section>
  );
};

export default Hero;
