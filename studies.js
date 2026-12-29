'use strict';
const byId=id=>document.getElementById(id);
const selection=name=>document.querySelector('input[name="'+name+'"]:checked').value;
function describeWing(){
  const word=selection("word"), timing=selection("date");
  const count=timing==="prior"?0:word==="all"?10:3;
  byId('choice').textContent=word;
  byId('tracing').href='wing/materials/'+timing+'L.png';
  byId('tally').textContent=count+" / 10";
  byId('marks').replaceChildren(...Array.from({length:10},(_,i)=>{
    const el=document.createElement('i');
    if(i<count)el.className='hit';
    return el;
  }));
  byId('why').textContent=timing==='prior'?
    'All ten withheld judgment. A recovered piece could still have been reset at X after the tracing was drawn.':
    word==='only'?'The other seven asked for a map or drawing. “Only” allows mortar in some of the remaining gaps.':
    'The tracing places X in an open gap after resetting. “All” designates every such gap for glass.';
}
function describeCapital(){
  const before=selection('revision')==='before';
  byId('pin').classList.toggle('later',before);
  byId('year').textContent=before?'1980':'1962';
  byId('change').textContent=before?'The survey postdates the repair. It cannot settle how far the rim projected in 1967. The earlier eligible measurements all put it at or above 10 mm.':'The survey now predates the repair. The low reading conflicts with several high ones. Only the model trained on pairs kept the reading in this case.';
}
for(const input of document.querySelectorAll('input[type="radio"]'))input.addEventListener('change',input.name==='revision'?describeCapital:describeWing);
window.addEventListener('pageshow',()=>{describeWing();describeCapital()});
describeWing();
describeCapital();
