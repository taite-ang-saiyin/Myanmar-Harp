import { useEffect } from 'react';
import { ArrowUp } from 'lucide-react';
import Hero from '@/components/Hero';
import SiteNav from '@/components/SiteNav';
import SiteSections from '@/components/SiteSections';
import './home.css';

const Home = () => {
  useEffect(() => {
    // A fragment can be present before React has mounted the destination section.
    const id = window.location.hash.slice(1);
    if (id) document.getElementById(id)?.scrollIntoView({ behavior: 'instant' });
  }, []);

  return (
    <div className="home-page">
      <SiteNav />
      <main>
        <Hero />
        <SiteSections />
      </main>
      <footer className="bg-[#2b190f] text-[#fff4e4]">
        <div className="mx-auto flex w-[89%] max-w-[1200px] flex-wrap items-center justify-between gap-4 border-t border-white/20 py-7 text-sm">
          <a href="#home" className="flex items-center gap-2 font-display text-xl font-semibold tracking-tight">
            <img src="/harp.svg" className="brightness-0 invert" alt="" width="32" height="32" /> Myanmar Harp
          </a>
          <a href="#home" className="inline-flex items-center gap-2 text-xs font-medium hover:underline sm:text-sm">
            Back to top <ArrowUp size={16} aria-hidden="true" />
          </a>
        </div>
      </footer>
    </div>
  );
};

export default Home;
