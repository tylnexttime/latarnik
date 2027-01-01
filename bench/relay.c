// Gatekeeper: accept only ALLOWED on LAN_IP:PORT, pipe to 127.0.0.1:TARGET. One client at a time. Spins while traffic flows.
// ./relay LAN_IP PORT TARGET SECONDS ALLOWED
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void opt(int s){int o=1,b=1<<21;setsockopt(s,IPPROTO_TCP,TCP_NODELAY,&o,4);setsockopt(s,SOL_SOCKET,SO_SNDBUF,&b,4);setsockopt(s,SOL_SOCKET,SO_RCVBUF,&b,4);fcntl(s,F_SETFL,O_NONBLOCK);}
static char buf[1<<20];
static int mv(int a,int b){ssize_t n=recv(a,buf,sizeof buf,0);if(n==0)return -1;if(n<0)return errno==EAGAIN||errno==EINTR?0:-1;
  for(ssize_t o=0;o<n;){ssize_t k=send(b,buf+o,n-o,MSG_NOSIGNAL);if(k>0)o+=k;else if(errno==EAGAIN){struct pollfd p={b,POLLOUT,0};poll(&p,1,1000);}else return -1;}return 1;}
int main(int c,char**v){if(c<6){fprintf(stderr,"relay LAN_IP PORT TARGET SECONDS ALLOWED\n");return 2;}alarm((unsigned)atof(v[4])+30);double end=now()+atof(v[4]);struct sockaddr_in a={.sin_family=AF_INET,.sin_port=htons(atoi(v[2]))},t=a,p;if(inet_pton(AF_INET,v[1],&a.sin_addr)!=1){fprintf(stderr,"not an IPv4 address: %s\n",v[1]);return 2;}
  t.sin_port=htons(atoi(v[3]));inet_pton(AF_INET,"127.0.0.1",&t.sin_addr);struct in_addr ok;if(inet_pton(AF_INET,v[5],&ok)!=1){fprintf(stderr,"not an IPv4 address: %s\n",v[5]);return 2;}
  int L=socket(AF_INET,SOCK_STREAM,0),o=1;setsockopt(L,SOL_SOCKET,SO_REUSEADDR,&o,4);if(bind(L,(void*)&a,sizeof a)||listen(L,4)){perror("bind");return 1;}
  while(now()<end){struct pollfd lp={L,POLLIN,0};if(poll(&lp,1,1000)<1)continue;socklen_t l=sizeof p;int s=accept(L,(void*)&p,&l);if(s<0)continue;
    if(p.sin_addr.s_addr!=ok.s_addr){close(s);continue;}int d=socket(AF_INET,SOCK_STREAM,0);if(connect(d,(void*)&t,sizeof t)){close(s);close(d);continue;}opt(s);opt(d);
    double last=now();while(now()<end){int x=mv(s,d),y=mv(d,s);if(x<0||y<0)break;if(x||y){last=now();continue;}if(now()-last>0.05){struct pollfd q[2]={{s,POLLIN,0},{d,POLLIN,0}};poll(q,2,500);}}
    close(s);close(d);}return 0;}
